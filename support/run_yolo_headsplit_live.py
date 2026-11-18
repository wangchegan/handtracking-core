#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""X5 实时运行 head-split 版 detector .bin（DFL 在 CPU 后处理）。

.bin 有 3 个输出（顺序与 ONNX 一致）：
  box_dist [1,64,8400]  4 边 × 16 bins，需做 DFL
  cls      [1, 2,8400]  已 sigmoid，左右手置信度
  kpts     [1,63,8400]  已是最终像素坐标 (21 点 × x,y,vis)

CPU 后处理：DFL(softmax→加权和) + dist2bbox(用 anchors.npz 的 anchor/stride)。

用法：
  python3 -B run_yolo_headsplit_live.py \
      --model models/yolo/detector_headsplit320_nv12.bin \
      --anchors models/yolo/anchors320.npz \
      --stream 8080 --cam-mask 1 --width 960 --height 540
"""

import argparse
import http.server
import os
import socketserver
import sys
import threading
import time
import urllib.parse
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from capture_calib_frames import StereoCamera, DEFAULT_BRIDGE  # noqa: E402


class State:
    def __init__(self):
        self.lock = threading.Lock()
        self.jpeg = None

S = State()


class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        p = urllib.parse.urlparse(self.path)
        if p.path in ("/", "/index.html"):
            body = (b'<!doctype html><html><head><meta charset="utf-8"><title>X5 YOLO head-split</title>'
                    b'</head><body style="margin:0;background:#111;text-align:center">'
                    b'<img src="/stream" style="width:100vw;max-width:900px"></body></html>')
            self.send_response(200); self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
        elif p.path == "/stream":
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame"); self.end_headers()
            try:
                while True:
                    with S.lock:
                        jpg = S.jpeg
                    if jpg is None:
                        time.sleep(0.02); continue
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                     + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
                    time.sleep(1 / 30.0)
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass
        else:
            self.send_error(404)


class Server(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True


# ---------------------------------------------------------------- 图像
def letterbox_nv12(nv12_bytes, sw, sh, size=640, pad_y=114):
    y = np.frombuffer(nv12_bytes, np.uint8, count=sw * sh).reshape(sh, sw)
    uv = np.frombuffer(nv12_bytes, np.uint8, offset=sw * sh,
                       count=sw * sh // 2).reshape(sh // 2, sw)
    r = min(size / sw, size / sh)
    nw = max(2, int(round(sw * r)) & ~1)
    nh = max(2, int(round(sh * r)) & ~1)
    ys = cv2.resize(y, (nw, nh), interpolation=cv2.INTER_LINEAR)
    uvs = cv2.resize(uv, (nw, nh // 2), interpolation=cv2.INTER_LINEAR)
    out = np.empty((size * 3 // 2, size), np.uint8)
    oy = ((size - nh) // 2) & ~1
    ox = ((size - nw) // 2) & ~1
    oY = out[:size]; oY[:] = pad_y
    oY[oy:oy + nh, ox:ox + nw] = ys
    oUV = out[size:]; oUV[:] = 128
    oUV[oy // 2: oy // 2 + nh // 2, ox:ox + nw] = uvs
    return out, r, ox, oy


def to_numpy(o):
    for attr in ("buffer", "numpy", "data"):
        v = getattr(o, attr, None)
        if v is None:
            continue
        try:
            return np.asarray(v() if callable(v) else v)
        except Exception:
            continue
    return np.asarray(o)


# ---------------------------------------------------------------- 后处理
BINS = np.arange(16, dtype=np.float32)


def dfl(d):
    """d: (4,16,K) -> ltrb (4,K)，单位 grid。只对候选 anchor 调用（避免 8400 次 exp）。"""
    m = d.max(axis=1, keepdims=True)
    e = np.exp(d - m)
    p = e / e.sum(axis=1, keepdims=True)
    return (p * BINS[None, :, None]).sum(axis=1)


def dist2bbox(ltrb, anchor, stride):
    """ltrb(grid) -> xywh(pixel)，anchor/stride 来自 anchors.npz。"""
    lt, rb = ltrb[:2], ltrb[2:4]
    x1y1 = anchor - lt
    x2y2 = anchor + rb
    cxy = (x1y1 + x2y2) * 0.5
    wh = x2y2 - x1y1
    return (np.concatenate([cxy, wh], axis=0) * stride[None, :])


LAST_STATS = {}


def nms_np(boxes, scores, iou_thr):
    """向量化贪心 NMS。

    原实现用 cv2.dnn.NMSBoxes(boxes.tolist(), ...)：候选框一多（几百~几千）会掉到
    20ms 以上（且手部出现时候选增多、耗时抖动），故改为 numpy 向量化。
    """
    if len(boxes) == 0:
        return np.zeros((0,), np.int64)
    order = scores.argsort()[::-1]
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    keep = []
    while order.size:
        i = order[0]
        keep.append(int(i))
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest]); yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest]); yy2 = np.minimum(y2[i], y2[rest])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        iou = inter / (areas[i] + areas[rest] - inter + 1e-9)
        order = rest[iou <= iou_thr]
    return np.asarray(keep, dtype=np.int64)


def postprocess(bd, cls, kp3, anchor, stride, conf_thr=0.25, iou_thr=0.45, max_cand=300):
    """只对置信度 > conf_thr 的候选 anchor 做 DFL：8400 -> 通常几十~几百个。

    bd:(4,16,8400) cls:(2,8400) kp3:(21,3,8400)
    """
    scores_all = cls.max(axis=0)
    # 全图最高分(哪怕低于阈值) + 它所在的位置 —— 用于事后判断
    # "是阈值挡住了" / "模型根本没看到" / "分数高但在别的地方(不是这只手)"
    if scores_all.size:
        _si = int(np.argmax(scores_all))
        LAST_STATS['smax'] = float(scores_all[_si])
        LAST_STATS['smax_xy'] = (float(anchor[0, _si] * stride[_si]),
                                 float(anchor[1, _si] * stride[_si]))
    else:
        LAST_STATS['smax'] = 0.0
        LAST_STATS['smax_xy'] = None
    cand = np.nonzero(scores_all > conf_thr)[0]
    if cand.size == 0:
        return (np.zeros((0, 4), np.float32), np.zeros((0,), np.float32),
                np.zeros((0,), np.int64), np.zeros((0, 21, 3), np.float32))
    if cand.size > max_cand:
        top = np.argpartition(scores_all[cand], -max_cand)[-max_cand:]
        cand = cand[top]
    ltrb = dfl(bd[:, :, cand])                                  # (4,K)
    xywh = dist2bbox(ltrb, anchor[:, cand], stride[cand])        # (4,K) pixel
    cx, cy, w, h = xywh
    boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1).astype(np.float32)
    scores = scores_all[cand].astype(np.float32)
    clsid = cls[:, cand].argmax(axis=0)
    kp = kp3[:, :, cand].transpose(2, 0, 1)                      # (K,21,3)
    idx = nms_np(boxes, scores, iou_thr)
    LAST_STATS['cand'] = int(cand.size)
    LAST_STATS['kept'] = int(len(idx))
    return boxes[idx], scores[idx], clsid[idx], kp[idx]


def draw(vis, boxes, scores, clsid, kp):
    for i in range(len(boxes)):
        x1, y1, x2, y2 = boxes[i].astype(int)
        color = (0, 255, 0) if clsid[i] == 0 else (0, 180, 255)
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        cv2.putText(vis, f"{'L' if clsid[i]==0 else 'R'} {scores[i]:.2f}", (x1, max(12, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        for k in range(21):
            px, py, pv = kp[i][k]
            if pv > 0.3:
                cv2.circle(vis, (int(px), int(py)), 2, (255, 128, 0), -1)
    return vis


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--anchors", required=True, help="anchors.npz (anchor/stride)")
    ap.add_argument("--imgsz", type=int, default=640,
                    help="模型输入边长，必须与 .bin 和 anchors.npz 一致（640 或 320）")
    ap.add_argument("--stream", type=int, default=8080)
    ap.add_argument("--cam-mask", type=int, default=1)
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--height", type=int, default=540)
    ap.add_argument("--raw-width", type=int, default=1920)
    ap.add_argument("--raw-height", type=int, default=1080)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.45)
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--bridge", default=DEFAULT_BRIDGE)
    args = ap.parse_args()

    z = np.load(args.anchors)
    anchor = z["anchor"].reshape(2, -1).astype(np.float32)     # (2,8400)
    stride = z["stride"].reshape(-1).astype(np.float32)        # (8400,)

    from hobot_dnn import pyeasy_dnn as dnn
    model = dnn.load(args.model)[0]
    outs_info = [o.properties for o in model.outputs] if hasattr(model, "outputs") else []
    print("[model] in", list(model.inputs[0].properties.shape),
          "outs", [list(getattr(o, "shape", [])) for o in outs_info])

    def fwd(nv12_bytes):
        last = None
        for arg in (nv12_bytes, [nv12_bytes]):
            try:
                return model.forward(arg)
            except Exception as exc:
                last = exc
        raise SystemExit(f"forward 失败: {last}")

    if args.stream > 0:
        threading.Thread(target=Server(("0.0.0.0", args.stream), Handler).serve_forever,
                         daemon=True).start()
        print(f"[stream] http://<板子IP>:{args.stream}")

    cam = StereoCamera(args.raw_width, args.raw_height, args.width, args.height,
                       args.cam_mask, args.bridge).open()
    for _ in range(max(0, args.warmup)):
        cam.get_nv12(0)

    n = 0; t_last = time.time(); fps = 0.0
    try:
        while True:
            t0 = time.perf_counter()
            raw = cam.get_nv12(0)
            lb, r, dx, dy = letterbox_nv12(raw, args.width, args.height, args.imgsz)
            t_pre = time.perf_counter()

            outs = fwd(np.frombuffer(lb.tobytes(), dtype=np.uint8))
            arrs = [to_numpy(o) for o in (outs if isinstance(outs, (list, tuple)) else [outs])]
            t_inf = time.perf_counter()

            bd = np.asarray(arrs[0], dtype=np.float32).reshape(4, 16, -1)
            cls = np.asarray(arrs[1], dtype=np.float32).reshape(2, -1)
            kp3 = np.asarray(arrs[2], dtype=np.float32).reshape(21, 3, -1)
            boxes, scores, clsid, kp = postprocess(bd, cls, kp3, anchor, stride,
                                                   args.conf, args.iou)
            t_post = time.perf_counter()

            vis = cv2.cvtColor(lb, cv2.COLOR_YUV2BGR_NV12)
            draw(vis, boxes, scores, clsid, kp)          # 坐标已在 640 域
            n += 1
            if time.time() - t_last >= 1.0:
                fps = n / (time.time() - t_last); n = 0; t_last = time.time()
            cv2.putText(vis, f"{fps:.1f}FPS hands:{len(boxes)} pre:{(t_pre-t0)*1000:.1f} "
                             f"inf:{(t_inf-t_pre)*1000:.1f} dfl:{(t_post-t_inf)*1000:.1f} ms",
                        (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

            if args.stream > 0:
                ok, enc = cv2.imencode(".jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, 75])
                if ok:
                    with S.lock:
                        S.jpeg = enc.tobytes()
            if args.show:
                cv2.imshow("yolo", vis)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    except KeyboardInterrupt:
        print("\n[stop] Ctrl+C")
    finally:
        cam.close()
        if args.show:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()