#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""E/F -> G -> H：进入 (I) ROI CenterDepth 之前的 CPU 链路。

  G 手中心   : 掌心 wrist(0) + MCP(5,9,13,17) 的均值；关键点不足时退回 bbox 中心
  H ROI crop : 在 960x540 NV12 全分辨率域裁剪，左右各按本目观测定位且同尺度
  计时       : 每段 perf_counter，用于"先测 CPU 成本、再谈优化"

坐标域约定
  跟踪状态(track)里的 box / kp 都在模型输入域(320 letterbox 像素)；
  每目分别用 (v - d) / r 换到图像域，ROI 窗口也在图像域定义。

不含任何 BPU 推理，也不持有相机缓冲：输入必须是 reader 给的独立 copy。
板端裁剪用 cv2.resize；没有 cv2 时回落到 numpy 双线性。
"""
import time

import numpy as np

try:                      # 板端有 cv2(4.11)，PC 上没有 -> 回落 numpy，便于本地自测
    import cv2
except ImportError:
    cv2 = None

PALM_IDS = (0, 5, 9, 13, 17)      # wrist + 4×MCP


def _bilinear(plane, x0, y0, sx, sy, out_w, out_h):
    """从 plane 里以 (x0,y0) 为左上、按 (sx,sy) 步长双线性采样到 out_w×out_h。"""
    h, w = plane.shape
    xs = x0 + np.arange(out_w, dtype=np.float32) * sx
    ys = y0 + np.arange(out_h, dtype=np.float32) * sy
    xi = np.clip(np.floor(xs).astype(np.int32), 0, w - 1)
    yi = np.clip(np.floor(ys).astype(np.int32), 0, h - 1)
    xj = np.clip(xi + 1, 0, w - 1)
    yj = np.clip(yi + 1, 0, h - 1)
    fx = np.clip(xs - xi, 0.0, 1.0)[None, :]
    fy = np.clip(ys - yi, 0.0, 1.0)[:, None]
    top = plane[np.ix_(yi, xi)].astype(np.float32)
    top += fx * (plane[np.ix_(yi, xj)] - top)
    bot = plane[np.ix_(yj, xi)].astype(np.float32)
    bot += fx * (plane[np.ix_(yj, xj)] - bot)
    top += fy * (bot - top)
    return top.astype(np.uint8)


def crop_nv12(nv12, img_h, x0, y0, win_w, win_h, out_w, out_h):
    """从 (h*3/2, w) 的 NV12 里裁 (x0,y0,win_w,win_h) 并缩放到 out_w×out_h。

    返回连续的 (out_h*3/2, out_w) NV12，即 BPU 可直接吃的输入布局。

    板端实测(960x540 -> 160x160)：cv2.resize 0.35 ms，numpy 双线性 9.2 ms，
    所以有 cv2 时优先用 cv2；没有 cv2(PC 自测) 才走 numpy。
    """
    wi, hi = int(win_w), int(win_h)
    xi, yi = int(x0), int(y0)
    if (xi | yi | wi | hi | out_w | out_h) & 1:
        raise ValueError("NV12 裁剪坐标和尺寸必须为偶数")
    if wi < 2 or hi < 2 or xi < 0 or yi < 0 or xi + wi > nv12.shape[1] or yi + hi > img_h:
        raise ValueError("NV12 裁剪窗口超出图像")
    y_plane = nv12[yi:yi + hi, xi:xi + wi]
    uv_plane = nv12[img_h + yi // 2:img_h + (yi + hi) // 2, xi:xi + wi]
    uv_pairs = uv_plane.reshape(hi // 2, wi // 2, 2)

    out = np.empty((out_h * 3 // 2, out_w), np.uint8)
    if cv2 is not None:
        out[:out_h] = cv2.resize(y_plane, (out_w, out_h),
                                 interpolation=cv2.INTER_LINEAR)
        out[out_h:] = cv2.resize(uv_pairs, (out_w // 2, out_h // 2),
                                 interpolation=cv2.INTER_LINEAR).reshape(out_h // 2, out_w)
        return out
    sx, sy = wi / out_w, hi / out_h
    out[:out_h] = _bilinear(y_plane, 0, 0, sx, sy, out_w, out_h)
    out[out_h:, 0::2] = _bilinear(uv_pairs[:, :, 0], 0, 0, sx, sy,
                                  out_w // 2, out_h // 2)
    out[out_h:, 1::2] = _bilinear(uv_pairs[:, :, 1], 0, 0, sx, sy,
                                  out_w // 2, out_h // 2)
    return out


def hand_center_2d(kp, box, vis_thr=0.3):
    """掌心中心(检测域)。kp 不可用时退回 bbox 中心。

    :returns (cx, cy, n_used)；完全没有输入时 (None, None, 0)
    """
    if kp is not None and len(kp) >= 21:
        pts = np.asarray(kp, dtype=np.float32)[list(PALM_IDS)]
        m = pts[:, 2] > vis_thr
        if int(m.sum()) >= 2:
            return float(pts[m, 0].mean()), float(pts[m, 1].mean()), int(m.sum())
    if box is not None:
        return ((box[0] + box[2]) * 0.5, (box[1] + box[3]) * 0.5, 0)
    return None, None, 0


def _rect(cx, cy, win, img_w, img_h):
    """等尺度偶数窗口；越界时平移并保留真实裁剪坐标。"""
    win = min(int(round(win / 2)) * 2, img_w, img_h)
    x0 = max(0, min(img_w - win, int(round((cx - win / 2) / 2)) * 2))
    y0 = max(0, min(img_h - win, int(round((cy - win / 2) / 2)) * 2))
    return x0, y0, win


class RoiDepthLink:
    """G + H：把跟踪结果变成左右目 ROI（I 的输入）。"""

    def __init__(self, img_w=960, img_h=540, roi_size=160, expand=1.5,
                 disp_pad_px=64.0, min_side_px=32.0, vis_thr=0.3):
        self.img_w, self.img_h = int(img_w), int(img_h)
        self.roi = int(roi_size)
        self.expand = float(expand)
        self.disp_pad = float(disp_pad_px)
        self.min_side = float(min_side_px)
        self.vis_thr = float(vis_thr)
        if self.img_w % 2 or self.img_h % 2 or self.roi <= 0 or self.roi % 2:
            raise ValueError("NV12 图像与 ROI 尺寸必须为正偶数")

    def process(self, tracks, meta_l, meta_r, nv12_l, nv12_r):
        """tracks: HandTracker 的输出; meta_l/meta_r: 各目的 (r, dx, dy)。

        :returns (rois, stats)。rois 里每个元素含 tid / 中心 / 窗口 / 两目 ROI。
        stats 是本次调用的分段耗时(ms)。
        """
        if nv12_l.shape != (self.img_h * 3 // 2, self.img_w) or nv12_r.shape != nv12_l.shape:
            raise ValueError("NV12 输入尺寸与 ROI 链路配置不一致")
        t_cen = t_l = t_r = t_rest = 0.0
        rois = []
        pc = time.perf_counter

        for tr in tracks or ():
            t_a = pc()
            # 深度网络需要同帧双目真实观测；预测框不提供可靠的双目对应。
            obs = tr.get("observed") or {}
            if not (obs.get("L") and obs.get("R")):
                continue
            centers, n_kp, side_det = {}, {}, 0.0
            for e, meta in (("L", meta_l), ("R", meta_r)):
                box = tr.get("box" + e)
                if box is None:
                    break
                cx, cy, n = hand_center_2d(tr.get("kp" + e), box, self.vis_thr)
                r, dx, dy = meta
                if cx is None or r <= 0:
                    break
                centers[e] = ((cx - dx) / r, (cy - dy) / r)
                n_kp[e] = n
                side_det = max(side_det, (box[2] - box[0]) / r,
                               (box[3] - box[1]) / r)
            t_b = pc()
            t_cen += t_b - t_a
            if len(centers) != 2 or side_det <= 0.0:
                continue

            win = max(self.min_side, side_det * self.expand + self.disp_pad)
            lx, ly, lw = _rect(*centers["L"], win, self.img_w, self.img_h)
            rx, ry, rw = _rect(*centers["R"], win, self.img_w, self.img_h)

            roi_l = crop_nv12(nv12_l, self.img_h, lx, ly, lw, lw, self.roi, self.roi)
            t_c = pc()
            t_l += t_c - t_b
            roi_r = crop_nv12(nv12_r, self.img_h, rx, ry, rw, rw, self.roi, self.roi)
            t_d = pc()
            t_r += t_d - t_c

            rois.append(dict(tid=tr.get("tid"), is_right=tr.get("is_right"),
                             score=tr.get("score"), centerL=centers["L"],
                             centerR=centers["R"], kp_used=n_kp,
                             windowL=(lx, ly, lw, lw), windowR=(rx, ry, rw, rw),
                             win=lw, roiL=roi_l, roiR=roi_r,
                             lumaL=float(roi_l[:self.roi].mean()),
                             lumaR=float(roi_r[:self.roi].mean())))
            t_rest += pc() - t_d

        stats = dict(n_tracks=len(tracks or ()), n_roi=len(rois),
                     t_center=t_cen * 1e3, t_cropL=t_l * 1e3,
                     t_cropR=t_r * 1e3, t_rest=t_rest * 1e3,
                     t_total=(t_cen + t_l + t_r + t_rest) * 1e3)
        return rois, stats
