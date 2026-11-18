#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Model adapters for the X5 full-pipeline performance prototype.

Each adapter owns exactly one ``.bin`` and is responsible for
  * packing the model input from the pipeline's NV12 crops,
  * submitting through :mod:`hbrt_engine_perf` (multi-input, non-blocking),
  * decoding the raw tensors back to float values using the *real* quantization
    metadata reported by the runtime (no guessed global scale).

Backends in this build:
  yolo   : detector_headsplit320_nv12.bin      (1x NV12 320x320 -> 3 tensors)
  depth  : DStereoV2.4_int16.bin               (2x NV12 640x352 -> disp/spx/initdisp)
  mano   : mobilehand_224_nv12.bin             (1x NV12 224x224 -> 1x39 params)
"""

import os
import threading

import numpy as np

try:
    import cv2
except ImportError:  # PC self-test fallback
    cv2 = None


# --------------------------------------------------------------------------
# NV12 helpers (pixel-centre convention: half-pixel centres, cv2 INTER_LINEAR)
# --------------------------------------------------------------------------
def _planes(nv12, h, w):
    y = nv12[:h, :w]
    uv = nv12[h:h + h // 2, :w].reshape(h // 2, w // 2, 2)
    return y, uv


def crop_resize_nv12(nv12_full, img_h, img_w, x0, y0, win_w, win_h, out_w, out_h, out=None):
    """Crop a window from a full-resolution NV12 frame and resize to (out_w,out_h).

    The crop geometry must be even (NV12 chroma alignment); the returned array is
    a contiguous ``(out_h*3//2, out_w)`` uint8 buffer, i.e. directly submit-ready.
    """
    wi, hi, xi, yi = int(win_w), int(win_h), int(x0), int(y0)
    if (xi | yi | wi | hi | out_w | out_h) & 1:
        raise ValueError("NV12 crop coordinates/sizes must be even")
    if wi < 2 or hi < 2 or xi < 0 or yi < 0 or xi + wi > img_w or yi + hi > img_h:
        raise ValueError("NV12 crop window outside the image")
    y = nv12_full[yi:yi + hi, xi:xi + wi]
    uv = nv12_full[img_h + yi // 2:img_h + (yi + hi) // 2,
                   xi:xi + wi].reshape(hi // 2, wi // 2, 2)
    reuse = out is not None
    out = _output(out, out_h, out_w)
    if cv2 is not None:
        if not reuse:
            out[:out_h] = cv2.resize(y, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
            out[out_h:] = cv2.resize(uv, (out_w // 2, out_h // 2),
                                     interpolation=cv2.INTER_LINEAR).reshape(out_h // 2, out_w)
            return out
        cv2.resize(y, (out_w, out_h), dst=out[:out_h], interpolation=cv2.INTER_LINEAR)
        cv2.resize(uv, (out_w // 2, out_h // 2),
                   dst=out[out_h:].reshape(out_h // 2, out_w // 2, 2), interpolation=cv2.INTER_LINEAR)
        return out
    out[:out_h] = _np_bilinear(y, out_w, out_h)
    out[out_h:, 0::2] = _np_bilinear(uv[:, :, 0], out_w // 2, out_h // 2)
    out[out_h:, 1::2] = _np_bilinear(uv[:, :, 1], out_w // 2, out_h // 2)
    return out


def _np_bilinear(plane, out_w, out_h):
    sh, sw = plane.shape[:2]
    ys = np.clip((np.arange(out_h) + 0.5) * sh / out_h - 0.5, 0, sh - 1).astype(np.float32)
    xs = np.clip((np.arange(out_w) + 0.5) * sw / out_w - 0.5, 0, sw - 1).astype(np.float32)
    y0 = np.floor(ys).astype(np.int32)
    x0 = np.floor(xs).astype(np.int32)
    y1 = np.minimum(y0 + 1, sh - 1)
    x1 = np.minimum(x0 + 1, sw - 1)
    fy = (ys - y0)[:, None]
    fx = (xs - x0)[None, :]
    p = plane.astype(np.float32)
    top = p[np.ix_(y0, x0)] * (1 - fx) + p[np.ix_(y0, x1)] * fx
    bot = p[np.ix_(y1, x0)] * (1 - fx) + p[np.ix_(y1, x1)] * fx
    return np.clip(top * (1 - fy) + bot * fy + 0.5, 0, 255).astype(np.uint8)


def mirror_nv12(nv12, h, w, out=None):
    """Horizontal mirror of an NV12 buffer (Y and interleaved UV, chroma-safe)."""
    out = _output(out, h, w)
    if np.shares_memory(out, nv12):
        raise ValueError("mirror destination must not alias source")
    out[:h] = nv12[:h, ::-1]
    uv = nv12[h:h + h // 2, :w].reshape(h // 2, w // 2, 2)
    out[h:] = uv[:, ::-1, :].reshape(h // 2, w)
    return out


def resize_nv12_full(nv12, src_h, src_w, out_w, out_h, out=None):
    """Whole-frame NV12 resize (shared_frame depth input)."""
    return crop_resize_nv12(nv12, src_h, src_w, 0, 0, src_w, src_h, out_w, out_h, out=out)


def _output(out, h, w):
    if out is None:
        return np.empty((h * 3 // 2, w), np.uint8)
    if out.shape != (h * 3 // 2, w) or out.dtype != np.uint8 or not out.flags.c_contiguous:
        raise ValueError("invalid NV12 destination")
    return out


class FrameBuffers:
    """One reusable buffer set per admitted frame; owner releases after drain."""
    def __init__(self, limit):
        self.free = [{} for _ in range(limit)]
        self.live = {}
        self.lock = threading.Lock()

    def acquire(self, owner):
        with self.lock:
            if owner in self.live or not self.free:
                raise RuntimeError("buffer lease unavailable")
            slot = self.free.pop()
            self.live[owner] = slot
            return slot

    @staticmethod
    def array(slot, name, shape):
        key = (name, shape)
        if key not in slot:
            slot[key] = np.empty(shape, np.uint8)
        return slot[key]

    def release(self, owner):
        with self.lock:
            if owner not in self.live:
                raise RuntimeError("duplicate buffer release")
            self.free.append(self.live.pop(owner))


# --------------------------------------------------------------------------
class ModelStats(object):
    """Per-model call counters, kept per measurement window."""

    def __init__(self):
        self.submit = 0
        self.complete = 0
        self.fail = 0
        self.wait_ms = []
        self.submit_ms = []

    def summary(self):
        w = np.asarray(self.wait_ms, dtype=np.float64) if self.wait_ms else np.zeros(2)
        s = np.asarray(self.submit_ms, dtype=np.float64) if self.submit_ms else np.zeros(2)
        return {
            "submit": self.submit, "complete": self.complete, "fail": self.fail,
            "wait_ms_mean": float(w.mean()) if len(w) else None,
            "wait_ms_p95": float(np.percentile(w, 95)) if len(w) else None,
            "submit_ms_mean": float(s.mean()) if len(s) else None,
            "submit_ms_p95": float(np.percentile(s, 95)) if len(s) else None,
        }


class YoloAdapter(object):
    """YOLO head-split detector; decoding reuses the production postprocess."""

    backend_id = "yolo_headsplit320_nv12"

    def __init__(self, engine, anchor, stride):
        self.engine = engine
        self.anchor = anchor
        self.stride = stride
        info = engine.info()
        if info["input_count"] != 1:
            raise RuntimeError("YOLO adapter expects 1 input")
        self.stats = ModelStats()
        self.input_bytes = info["inputs"][0]["valid_bytes"]
        self.input_name_shape = tuple(info["inputs"][0]["shape"])

    def submit(self, lb_nv12):
        return self.engine.try_submit([np.ascontiguousarray(lb_nv12)])

    def decode(self, outs):
        return outs


class DepthAdapter(object):
    """DStereoV2.4 int16 stereo proxy: centre disparity from a 2-input cascade."""

    backend_id = "dstereo_v24_int16_proxy"

    def __init__(self, engine):
        self.engine = engine
        info = engine.info()
        if info["input_count"] != 2:
            raise RuntimeError("depth adapter expects 2 NV12 inputs")
        self.in_h, self.in_w = int(info["inputs"][0]["shape"][2]), int(info["inputs"][0]["shape"][3])
        self.stats = ModelStats()
        outs = info["outputs"]
        self.disp_scale = list(outs[0].get("scale") or [])
        self.spx_scale = list(outs[1].get("scale") or [])
        self.d_h, self.d_w = int(outs[0]["shape"][2]), int(outs[0]["shape"][3])
        self.out_h, self.out_w = int(outs[1]["shape"][2]), int(outs[1]["shape"][3])
        self.ch = int(outs[0]["shape"][1])
        self.scale_h = self.out_h // self.d_h
        self.scale_w = self.out_w // self.d_w
        if len(self.disp_scale) >= self.ch:
            self._ds = np.asarray(self.disp_scale[:self.ch], np.float32)
        elif len(self.disp_scale) == 1:
            self._ds = np.full(self.ch, self.disp_scale[0], np.float32)
        else:
            raise RuntimeError("depth output 0 has no usable scale (%r)" % (self.disp_scale,))
        self._ss = np.float32(self.spx_scale[0]) if self.spx_scale else np.float32(1.0)
        # upsampled reproducer for the (y//4, x//4) nearest-neighbour basis
        self._rows = (np.arange(self.out_h) // self.scale_h)
        self._cols = (np.arange(self.out_w) // self.scale_w)

    def submit(self, left_nv12, right_nv12):
        return self.engine.try_submit([np.ascontiguousarray(left_nv12),
                                       np.ascontiguousarray(right_nv12)])

    def decode(self, outs):
        """Full 352x640 disparity map (kept for benches / visualisation).

        注意：整图解码在 A55 上要 76 ms，比一次推理（68 ms）还贵。流水线里不要用它，
        用 :meth:`sample_from_raw` 只解需要的 5x5 邻域。
        """
        disp = np.asarray(outs[0])
        spx = np.asarray(outs[1])
        disp = disp.reshape(self.ch, self.d_h, self.d_w)
        spx = spx.reshape(self.ch, self.out_h, self.out_w)
        out = np.zeros((self.out_h, self.out_w), np.float32)
        for c in range(self.ch):
            d_up = disp[c][np.ix_(self._rows, self._cols)].astype(np.float32)
            out += d_up * spx[c].astype(np.float32) * np.float32(self._ds[c] * self._ss)
        return out

    def sample_from_raw(self, outs, x, y, radius=2):
        """只解码 (x, y) 处的 (2r+1)^2 邻域，语义与 decode()+sample_center 完全一致。

        解码算术仍是参考 C++ 的合同：
            out[py,px] = Σ_c disp[c, py//4, px//4] * spx[c, py, px] * (scale_c * spx_scale)
        只是不再把 9x352x640 整张图算出来。
        """
        x0, x1 = max(0, int(x) - radius), min(self.out_w, int(x) + radius + 1)
        y0, y1 = max(0, int(y) - radius), min(self.out_h, int(y) + radius + 1)
        if x1 <= x0 or y1 <= y0:
            return None, {"positive_finite_fraction": 0.0, "sampled_pixels": 0,
                          "valid_pixels": 0, "disparity_model_px": None,
                          "depth_numeric_valid": False, "decode_mode": "patch",
                          "patch_oob": True}
        disp = np.asarray(outs[0]).reshape(self.ch, self.d_h, self.d_w)
        spx = np.asarray(outs[1]).reshape(self.ch, self.out_h, self.out_w)
        rows4 = np.clip(np.arange(y0, y1) // self.scale_h, 0, self.d_h - 1)
        cols4 = np.clip(np.arange(x0, x1) // self.scale_w, 0, self.d_w - 1)
        d = disp[:, rows4][:, :, cols4].astype(np.float32)      # (C, h, w)
        s = spx[:, y0:y1, x0:x1].astype(np.float32)             # (C, h, w)
        patch = (d * s * (self._ds * self._ss)[:, None, None]).sum(axis=0).ravel()
        finite = np.isfinite(patch)
        pos = patch[finite & (patch > 0)]
        info = {"positive_finite_fraction": float(pos.size) / float(patch.size) if patch.size else 0.0,
                "sampled_pixels": int(patch.size), "valid_pixels": int(pos.size),
                "decode_mode": "patch"}
        if pos.size == 0:
            info["disparity_model_px"] = None
            info["depth_numeric_valid"] = False
            return None, info
        info["disparity_model_px"] = float(np.median(pos))
        info["depth_numeric_valid"] = True
        return info["disparity_model_px"], info

    def sample_center(self, disp_map, x, y, radius=2):
        """Median of the finite positive 5x5 neighbourhood at the mapped centre."""
        h, w = disp_map.shape
        x0, x1 = max(0, int(x) - radius), min(w, int(x) + radius + 1)
        y0, y1 = max(0, int(y) - radius), min(h, int(y) + radius + 1)
        patch = disp_map[y0:y1, x0:x1].ravel()
        finite = np.isfinite(patch)
        pos = patch[finite & (patch > 0)]
        total = int(patch.size)
        info = {"positive_finite_fraction": float(pos.size) / float(total) if total else 0.0,
                "sampled_pixels": total, "valid_pixels": int(pos.size)}
        if pos.size == 0:
            info["disparity_model_px"] = None
            info["depth_numeric_valid"] = False
            return None, info
        info["disparity_model_px"] = float(np.median(pos))
        info["depth_numeric_valid"] = True
        return info["disparity_model_px"], info


class ManoAdapter(object):
    """MobileHand: 1x NV12 224x224 -> 39 params (scale, trans2, rvec3, beta10, ang23)."""

    backend_id = "mobilehand_freihand_224"

    def __init__(self, engine):
        self.engine = engine
        info = engine.info()
        self.stats = ModelStats()
        self.in_h = int(info["inputs"][0]["shape"][2])
        self.in_w = int(info["inputs"][0]["shape"][3])
        o = info["outputs"][0]
        self.out_shape = tuple(o["shape"])
        self.out_scale = list(o.get("scale") or [])
        self.out_dtype = int(o["dtype"])

    def submit(self, nv12_224):
        return self.engine.try_submit([np.ascontiguousarray(nv12_224)])

    def decode(self, outs):
        raw = np.asarray(outs[0]).reshape(-1).astype(np.float32)
        if self.out_scale:
            # SCALE dequantization; element-wise when the run reports one value
            s = np.asarray(self.out_scale, np.float32)
            raw = raw * (s if s.size == raw.size else np.float32(s[0]))
        return raw

    @staticmethod
    def split_params(p):
        return {"scale": float(p[0]), "trans": p[1:3].copy(), "rvec": p[3:6].copy(),
                "beta": p[6:16].copy(), "ang": p[16:39].copy()}


def build_yolo_inputs(lb_l, lb_r):
    return np.ascontiguousarray(lb_l), np.ascontiguousarray(lb_r)


class LightStereoAdapter(object):
    """LightStereo（midas 分支）adapter：2× RGB NHWC -> 1× float32 视差图。

    与 DStereo 的合同**完全不同**，因此是独立实现，不复用 disp+spx 解码：
      * 输入：``left``/``right``，HB_DNN_IMG_TYPE_RGB，NHWC (1,352,640,3)，675,840 B/目
        —— 流水线给的是 NV12，所以这里要就地做 NV12->RGB888 转换（成本计入 model_submit）
      * 输出：``disp_pred``，F32 (1,1,352,640)，**无量化**，直接读即为视差（模型像素）
      * 视差的物理尺度/符号未与参考实现对照过 → 只当"模型像素"用，
        记录 ``disp_scale_known=False``，不得据此声称度量正确。
    """

    backend_id = "lightstereo_midas_640x352"
    disp_scale_known = False

    def __init__(self, engine):
        self.engine = engine
        info = engine.info()
        if info["input_count"] != 2:
            raise RuntimeError("lightstereo adapter expects 2 inputs, got %d"
                               % info["input_count"])
        shp = info["inputs"][0]["shape"]          # (1,352,640,3) NHWC
        if len(shp) != 4:
            raise RuntimeError("lightstereo input shape unexpected: %r" % (shp,))
        self.in_h, self.in_w = int(shp[1]), int(shp[2])
        o = info["outputs"][0]["shape"]           # (1,1,352,640)
        self.out_h, self.out_w = int(o[2]), int(o[3])
        self.ch = 1
        self.scale_h = self.out_h // self.in_h if self.in_h else 1
        self.scale_w = self.out_w // self.in_w if self.in_w else 1
        # 上游部署合同默认按 NCHW 平面 int8（减 128）送字节；hwc_uint8 仅用于对照实验
        self.input_format = os.environ.get("LS_INPUT_FORMAT", "nchw_int8")
        self.stats = ModelStats()

    def to_rgb(self, nv12):
        img = np.frombuffer(nv12, np.uint8).reshape(self.in_h * 3 // 2, self.in_w)
        if cv2 is not None:
            rgb = cv2.cvtColor(img, cv2.COLOR_YUV2RGB_NV12)
        else:  # 无 cv2 时的 BT.601 全范围回退（只用于自测，数值与 cv2 可能略有差异）
            y = img[:self.in_h].astype(np.float32)
            uv = img[self.in_h:].reshape(self.in_h // 2, self.in_w // 2, 2).astype(np.float32)
            u = np.repeat(np.repeat(uv[:, :, 0], 2, 0), 2, 1) - 128.0
            v = np.repeat(np.repeat(uv[:, :, 1], 2, 0), 2, 1) - 128.0
            r = y + 1.402 * v
            g = y - 0.344136 * u - 0.714136 * v
            b = y + 1.772 * u
            rgb = np.stack([r, g, b], axis=2)
        return np.ascontiguousarray(np.clip(rgb, 0, 255).astype(np.uint8))

    def to_nchw_int8(self, nv12):
        """上游部署合同：RGB 各通道减 128 后按 NCHW 平面字节排列（int8）。

        张量元信息写的是 NHWC/RGB，但**字节排布**要按 NCHW 平面送，
        这是部署侧的约定，不能只按张量元信息推断。
        """
        rgb = self.to_rgb(nv12)
        x = rgb.astype(np.int16) - 128
        x = np.clip(x, -128, 127).astype(np.int8)
        return np.ascontiguousarray(x.transpose(2, 0, 1)).tobytes()

    def pack(self, nv12):
        if self.input_format == "nchw_int8":
            return self.to_nchw_int8(nv12)
        return self.to_rgb(nv12)

    def submit(self, left_nv12, right_nv12):
        return self.engine.try_submit([self.pack(left_nv12), self.pack(right_nv12)])

    def decode(self, outs):
        """整张 float32 视差图（352x640）。"""
        m = np.asarray(outs[0], np.float32).reshape(self.out_h, self.out_w)
        return m

    def sample_from_raw(self, outs, x, y, radius=2):
        """只读 (x,y) 的 5x5 邻域，返回正有限值中位数。语义与 DStereo 版一致。"""
        x0, x1 = max(0, int(x) - radius), min(self.out_w, int(x) + radius + 1)
        y0, y1 = max(0, int(y) - radius), min(self.out_h, int(y) + radius + 1)
        if x1 <= x0 or y1 <= y0:
            return None, {"positive_finite_fraction": 0.0, "sampled_pixels": 0,
                          "valid_pixels": 0, "disparity_model_px": None,
                          "depth_numeric_valid": False, "decode_mode": "patch_float",
                          "patch_oob": True, "disp_scale_known": False}
        m = np.asarray(outs[0], np.float32).reshape(self.out_h, self.out_w)
        patch = m[y0:y1, x0:x1].ravel()
        finite = np.isfinite(patch)
        pos = patch[finite & (patch > 0)]
        info = {"positive_finite_fraction": float(pos.size) / float(patch.size) if patch.size else 0.0,
                "sampled_pixels": int(patch.size), "valid_pixels": int(pos.size),
                "decode_mode": "patch_float", "disp_scale_known": False}
        if pos.size == 0:
            info["disparity_model_px"] = None
            info["depth_numeric_valid"] = False
            return None, info
        info["disparity_model_px"] = float(np.median(pos))
        info["depth_numeric_valid"] = True
        return info["disparity_model_px"], info

    def sample_center(self, disp_map, x, y, radius=2):
        m = np.asarray(disp_map, np.float32)
        x0, x1 = max(0, int(x) - radius), min(m.shape[1], int(x) + radius + 1)
        y0, y1 = max(0, int(y) - radius), min(m.shape[0], int(y) + radius + 1)
        patch = m[y0:y1, x0:x1].ravel()
        pos = patch[np.isfinite(patch) & (patch > 0)]
        if pos.size == 0:
            return None, {"positive_finite_fraction": 0.0, "sampled_pixels": int(patch.size),
                          "valid_pixels": 0, "disparity_model_px": None,
                          "depth_numeric_valid": False, "decode_mode": "map_float"}
        return float(np.median(pos)), {"positive_finite_fraction": pos.size / float(patch.size),
                                       "sampled_pixels": int(patch.size),
                                       "valid_pixels": int(pos.size),
                                       "decode_mode": "map_float", "depth_numeric_valid": True}
