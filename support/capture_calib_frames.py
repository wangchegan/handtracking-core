#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""RDK X5 端采集 YOLO 校准图：预览 -> 触发 -> 等待 N 秒 -> 成对保存左右目。

功能：
  预览     --stream PORT 起一个 MJPEG 网页，浏览器打开 http://<板子IP>:PORT
  触发     网页上点「开始截取」按钮 / 按 S 键 / 终端回车 -> 排队，并等待 --start-delay 秒
  保存     每触发一次存 --num-frames 对：left/left_%05d.jpg + right/right_%05d.jpg
  去畸变   可选：给了 --camera-params 才去畸变（现在没有标定，默认不做）

左右目关系：**成对截取**，不是轮流。每轮先取 cam0(左) 再取 cam1(右)，
两张图用同一个序号保存为一对。注意两路 MIPI 是先后读取、非硬件同步，
快速运动时左右目可能有 ~1 帧以内的偏移。

示例（X5 上，无标定 + 网页预览 + 按键触发 + 5s 延迟启动）：
  python3 -B capture_calib_frames.py --out data/calib_frames \
      --trigger manual --num-frames 20 --stream 8080 --start-delay 5
  # 浏览器打开 http://<board-ip>:8080 ，点按钮或按 S，5 秒后开始截取 20 对

自动抽帧（不要预览、不要按键）：
  python3 -B capture_calib_frames.py --out data/calib_frames \
      --trigger auto --every-n-frames 15 --num-frames 120
"""

import argparse
import ctypes
import http.server
import json
import os
import socketserver
import sys
import threading
import time
import urllib.parse
from pathlib import Path

import cv2
import numpy as np

DEFAULT_BRIDGE = os.environ.get(
    "IMAX219_BRIDGE", str(Path(__file__).resolve().parents[1] / "native" / "libimax219_bridge.so")
)


# ============================================================ 预览/触发共享状态
class State:
    def __init__(self):
        self.lock = threading.Lock()
        self.jpeg = None          # 最新预览帧 (bytes)
        self.pending = 0          # 还要再存几对
        self.saved = 0            # 已存总对数
        self.armed = 0            # 历史上被触发次数
        self.start_at = 0.0       # 计划开始保存的时间戳；0.0=未武装

S = State()


def queue_capture(n, delay):
    """把一次触发排进队列。若已在延迟中，则沿用同一个 start_at。"""
    with S.lock:
        S.pending += n
        S.armed += 1
        if S.start_at == 0.0:
            S.start_at = time.time() + delay
        return S.start_at


def build_page(default_n):
    return ("""<!doctype html><html><head><meta charset="utf-8">
<title>X5 采图</title></head>
<body style="margin:0;background:#111;color:#eee;font-family:sans-serif;text-align:center">
<img src="/stream" style="width:100vw;max-width:1100px;display:block;margin:0 auto">
<div style="padding:10px">
  <button style="font-size:20px;padding:10px 28px" onclick="cap()">开始截取 %d 对</button>
  <span id="msg" style="margin-left:14px;color:#8f8"></span>
</div>
<script>
async function cap(){
  const r = await fetch('/capture?n=%d');
  document.getElementById('msg').textContent = await r.text();
}
document.addEventListener('keydown', e=>{
  if(e.key==='s'||e.key==='S'||e.key===' '){ e.preventDefault(); cap(); }
});
async function poll(){
  try{ const r=await fetch('/status'); document.getElementById('msg').textContent=await r.text(); }catch(e){}
  setTimeout(poll, 700);
}
poll();
</script></body></html>""" % (default_n, default_n)).encode("utf-8")


class Handler(http.server.BaseHTTPRequestHandler):
    default_n = 20
    start_delay = 5.0

    def log_message(self, *a):
        pass

    def do_GET(self):
        path = urllib.parse.urlparse(self.path)
        if path.path in ("/", "/index.html"):
            body = build_page(self.default_n)
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        elif path.path == "/capture":
            q = urllib.parse.parse_qs(path.query)
            try:
                n = int(q.get("n", [self.default_n])[0])
            except ValueError:
                n = self.default_n
            n = max(1, n)
            first = (S.start_at == 0.0)
            queue_capture(n, self.start_delay)
            with S.lock:
                rem = max(0.0, S.start_at - time.time())
                if first:
                    msg = f"已排队 {n} 对，{rem:.1f}s 后开始截取"
                else:
                    msg = f"已排队 {n} 对，倒计时中 {rem:.1f}s"
            body = msg.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        elif path.path == "/status":
            with S.lock:
                rem = S.start_at - time.time()
                if S.start_at > 0.0 and rem > 0:
                    msg = f"倒计时 {rem:.1f}s 后开始，待存 {S.pending} 对，已存 {S.saved} 对"
                else:
                    msg = f"已存 {S.saved} 对，待存 {S.pending} 对"
            body = msg.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        elif path.path == "/stream":
            self.send_response(200)
            self.send_header("Content-Type",
                             "multipart/x-mixed-replace; boundary=frame")
            self.end_headers()
            try:
                while True:
                    with S.lock:
                        jpg = S.jpeg
                    if jpg is None:
                        time.sleep(0.05)
                        continue
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n"
                                     b"Content-Length: " + str(len(jpg)).encode()
                                     + b"\r\n\r\n" + jpg + b"\r\n")
                    time.sleep(1.0 / 15.0)
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass
        else:
            self.send_error(404)


class ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True


def start_server(port, default_n, start_delay):
    Handler.default_n = default_n
    Handler.start_delay = float(start_delay)
    srv = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def start_stdin_trigger(default_n, start_delay):
    """终端里按回车也触发一次（SSH 场景好用），同样带延迟。"""
    def loop():
        for _ in sys.stdin:
            queue_capture(default_n, start_delay)
            print(f"\n[trigger] 终端回车 -> 排队 {default_n} 对，"
                  f"{start_delay:.1f}s 后开始", flush=True)
    threading.Thread(target=loop, daemon=True).start()


# ============================================================ 标定 / 去畸变
def load_camera_params(path):
    with Path(path).open("r", encoding="utf-8") as fh:
        cameras = {
            cam.get("eye"): cam
            for cam in json.load(fh).get("cameras", [])
            if cam.get("eye") in ("left", "right")
        }
    if set(cameras) != {"left", "right"}:
        raise ValueError(f"{path} 必须同时包含 left / right 两眼")
    out = {}
    for eye, cam in cameras.items():
        it = cam["intrinsics"]
        k = np.array([[float(it["focalX"]), 0.0, float(it["centerX"])],
                      [0.0, float(it["focalY"]), float(it["centerY"])],
                      [0.0, 0.0, 1.0]], dtype=np.float64)
        d = np.asarray([float(v) for v in it["radialDistortion"][:4]],
                       dtype=np.float64)
        out[eye] = (k, d, (int(cam["width"]), int(cam["height"])))
    if out["left"][2] != out["right"][2]:
        raise ValueError("左右目标定尺寸不一致")
    return out


def build_maps(camera_params):
    maps = {}
    for eye, (k, d, (w, h)) in camera_params.items():
        maps[eye] = cv2.fisheye.initUndistortRectifyMap(
            k, d, np.eye(3, dtype=np.float64), k, (w, h), cv2.CV_32FC1)
    return maps


# ============================================================ 双目相机
class StereoCamera:
    """通过 libimax219_bridge.so 打开两路 IMX219（bit0=左, bit1=右）。"""

    def __init__(self, raw_w, raw_h, out_w, out_h, mask=3, bridge=DEFAULT_BRIDGE):
        self.lib = ctypes.CDLL(bridge)
        self.lib.imax219_open.argtypes = [ctypes.c_int] * 6
        self.lib.imax219_open.restype = ctypes.c_int
        self.lib.imax219_get_nv12.argtypes = [
            ctypes.c_int, ctypes.POINTER(ctypes.c_ubyte), ctypes.c_int, ctypes.c_int]
        self.lib.imax219_get_nv12.restype = ctypes.c_int
        self.lib.imax219_close.argtypes = []
        self.lib.imax219_close.restype = ctypes.c_int
        self.lib.imax219_last_error.argtypes = []
        self.lib.imax219_last_error.restype = ctypes.c_char_p
        self.raw_w, self.raw_h = int(raw_w), int(raw_h)
        self.out_w, self.out_h = int(out_w), int(out_h)
        self.mask = int(mask)
        self.opened = False
        self._bufs = {}          # cam_id -> 复用的 ctypes 帧缓冲（避免每帧新建 777KB 对象）

    def _err(self):
        m = self.lib.imax219_last_error()
        return m.decode("utf-8", "replace") if m else "unknown error"

    def open(self):
        ret = self.lib.imax219_open(self.raw_w, self.raw_h,
                                    self.out_w, self.out_h, -1, self.mask)
        if ret != 0:
            raise RuntimeError(f"imax219_open failed: {ret}: {self._err()}")
        self.opened = True
        size = self.out_w * self.out_h * 3 // 2
        for cid in (0, 1):
            self._bufs.setdefault(cid, (ctypes.c_ubyte * size)())
        return self

    def get_nv12_view(self, cam_id):
        """取一帧 NV12，返回**复用缓冲的零拷贝 numpy 视图** (h*3//2, w)。

        与旧实现 `bytes((c_ubyte*size)())` 的区别（板端实测 300 次均值）：
            bytes(ctypes array) = 1.68 ms/次   ← 慢在 Python 层的逐字节转换
            numpy 视图          = 0.00 ms/次   ← 直接指向同一块内存
        每帧每目省 ~1.7ms，并消除多线程下 12~17ms 的随机尖峰（p95）。

        注意：同一相机的下一次调用会覆盖这块内存。当前每个相机只有一个读取
        线程、取到帧后立刻做完 letterbox/预览，因此是安全的。
        """
        size = self.out_w * self.out_h * 3 // 2
        buf = self._bufs.get(cam_id)
        if buf is None:
            buf = (ctypes.c_ubyte * size)()
            self._bufs[cam_id] = buf
        ret = self.lib.imax219_get_nv12(cam_id, buf, size, 2000)
        if ret != 0:
            raise RuntimeError(f"imax219_get_nv12({cam_id}) failed: {ret}: {self._err()}")
        return np.frombuffer(buf, dtype=np.uint8).reshape(self.out_h * 3 // 2, self.out_w)

    def get_nv12(self, cam_id):
        """兼容旧接口：返回 bytes（内部已改走零拷贝视图 + tobytes）。"""
        return self.get_nv12_view(cam_id).tobytes()

    def get_bgr(self, cam_id):
        nv12 = np.frombuffer(self.get_nv12(cam_id), dtype=np.uint8).reshape(
            (self.out_h + self.out_h // 2, self.out_w))
        return cv2.cvtColor(nv12, cv2.COLOR_YUV2BGR_NV12)

    def close(self):
        if self.opened:
            self.lib.imax219_close()
            self.opened = False


# ============================================================ 主流程
def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True, help="输出目录")
    p.add_argument("--camera-params", default="",
                   help="camera_params_*.json；留空=不去畸变（当前默认）")
    p.add_argument("--trigger", choices=("auto", "manual"), default="auto",
                   help="auto=自动抽帧；manual=网页按钮/按键触发")
    p.add_argument("--num-frames", type=int, default=20,
                   help="每次触发保存的对数（auto 模式下=总共对数）")
    p.add_argument("--every-n-frames", type=int, default=15, help="auto: 每 N 帧存 1 对")
    p.add_argument("--interval-s", type=float, default=0.0, help="auto: 按秒抽帧")
    p.add_argument("--start-delay", type=float, default=5.0,
                   help="manual: 触发后延迟多少秒才开始保存（默认 5s）")
    p.add_argument("--stream", type=int, default=0, help="MJPEG 预览端口，0=关闭")
    p.add_argument("--stream-fps", type=float, default=15.0)
    p.add_argument("--width", type=int, default=1920)
    p.add_argument("--height", type=int, default=1080)
    p.add_argument("--raw-width", type=int, default=1920)
    p.add_argument("--raw-height", type=int, default=1080)
    p.add_argument("--cam-mask", type=int, default=3, help="bit0=左,bit1=右,默认 3=两路")
    p.add_argument("--bridge", default=DEFAULT_BRIDGE)
    p.add_argument("--warmup", type=int, default=15)
    p.add_argument("--jpeg-quality", type=int, default=95)
    p.add_argument("--max-seconds", type=float, default=0.0, help="最长运行时间，0=不限")
    return p.parse_args()


def main():
    args = parse_args()

    if args.camera_params:
        cam_params = load_camera_params(args.camera_params)
        w, h = cam_params["left"][2]
        maps = build_maps(cam_params)
        print(f"[mode] 去畸变 ON  单眼 {w}x{h}")
    else:
        cam_params, maps = None, None
        w, h = args.width, args.height
        print(f"[mode] 去畸变 OFF（无标定）单眼 {w}x{h}")

    out = Path(args.out)
    (out / "left").mkdir(parents=True, exist_ok=True)
    (out / "right").mkdir(parents=True, exist_ok=True)

    if args.stream > 0:
        start_server(args.stream, args.num_frames, args.start_delay)
        print(f"[stream] 浏览器打开 http://<板子IP>:{args.stream}")
    if args.trigger == "manual":
        start_stdin_trigger(args.num_frames, args.start_delay)
        print(f"[trigger] manual: 网页按钮 / 网页按 S / 终端回车 -> 各存 {args.num_frames} 对"
              f"（触发后延迟 {args.start_delay:.1f}s 开始）")
    else:
        print(f"[trigger] auto: 共存 {args.num_frames} 对"
              + (f"，每 {args.interval_s}s" if args.interval_s > 0
                 else f"，每 {args.every_n_frames} 帧"))

    cam = StereoCamera(args.raw_width, args.raw_height, w, h, args.cam_mask, args.bridge)
    cam.open()
    print("[cam] opened, warmup ...")
    for _ in range(max(0, args.warmup)):
        cam.get_nv12(0); cam.get_nv12(1)

    jpg = [cv2.IMWRITE_JPEG_QUALITY, int(args.jpeg_quality)]
    pv = [cv2.IMWRITE_JPEG_QUALITY, 70]
    t0 = time.time()
    frame_id = 0
    last_save = 0.0
    last_prev = 0.0
    saved = 0
    last_countdown = -1
    try:
        while True:
            left = cam.get_bgr(0)          # 左目
            right = cam.get_bgr(1)         # 右目（成对）
            now = time.time()

            # --- 预览：左右拼一起，缩到 480x270/眼 ---
            if args.stream > 0 and (now - last_prev) >= 1.0 / args.stream_fps:
                lw = cv2.resize(left, (480, 270))
                rw = cv2.resize(right, (480, 270))
                cv2.putText(lw, "LEFT", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.putText(rw, "RIGHT", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                # 倒计时叠加，让操作者知道啥时候开始拍
                with S.lock:
                    start_at = S.start_at
                    pend = S.pending
                if start_at > 0 and now < start_at and pend > 0:
                    cd = start_at - now
                    txt = f"START IN {cd:4.1f}s"
                    cv2.putText(lw, txt, (8, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                                (0, 200, 255), 2)
                    cv2.putText(rw, txt, (8, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                                (0, 200, 255), 2)
                    if int(cd) != last_countdown:
                        last_countdown = int(cd)
                        print(f"[countdown] {cd:.1f}s -> 开始截取 {pend} 对", flush=True)
                ok, enc = cv2.imencode(".jpg", np.concatenate([lw, rw], axis=1), pv)
                if ok:
                    with S.lock:
                        S.jpeg = enc.tobytes()
                last_prev = now

            # --- 决定这一帧是否保存 ---
            if args.trigger == "manual":
                with S.lock:
                    ready = (S.pending > 0 and S.start_at > 0.0
                             and now >= S.start_at)
                    if ready:
                        S.pending -= 1
                        if S.pending == 0:
                            S.start_at = 0.0     # 复位，下次触发重新倒计时
                do_save = ready
            else:
                do_save = ((now - last_save) >= args.interval_s
                           if args.interval_s > 0
                           else (frame_id % args.every_n_frames == 0))
            frame_id += 1
            if not do_save:
                continue
            last_save = now

            lu = cv2.remap(left, maps["left"][0], maps["left"][1], cv2.INTER_LINEAR) if maps else left
            ru = cv2.remap(right, maps["right"][0], maps["right"][1], cv2.INTER_LINEAR) if maps else right

            name = f"{saved:05d}.jpg"
            cv2.imwrite(str(out / "left" / f"left_{name}"), lu, jpg)
            cv2.imwrite(str(out / "right" / f"right_{name}"), ru, jpg)
            saved += 1
            with S.lock:
                S.saved = saved
            print(f"[save] {saved} 对  ({time.time()-t0:.1f}s)", flush=True)

            if args.trigger == "auto" and saved >= args.num_frames:
                break
            if args.max_seconds > 0 and (time.time() - t0) >= args.max_seconds:
                break
    except KeyboardInterrupt:
        print("\n[stop] Ctrl+C")
    finally:
        cam.close()

    print(f"[done] 共保存 {saved} 对到 {out}")


if __name__ == "__main__":
    sys.exit(main())