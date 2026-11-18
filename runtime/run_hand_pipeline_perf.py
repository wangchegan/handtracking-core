#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""X5 端侧简化全链路性能入口（algorithm_id=x5_simplified_v2）。

与生产入口 `run_yolo_headsplit_stereo_pipe.py` 的关系
----------------------------------------------------
* 生产入口、`hbrt_engine`、YOLO 模型与 anchors 全部保持不动，本文件是**独立新增**入口；
* 复用：相机桥接 `StereoCamera`、letterbox `letterbox_nv12`、YOLO 后处理
  `postprocess`、在线匈牙利匹配 `HandTracker`、ROI 窗口工具 `hand_center_2d/_rect`；
* 新增：多输入 `hbrt_engine_perf`、双目深度代理（DStereo）、MobileHand 回归、
  CPU MANO / rigid-root / EMA / 碰撞代理，以及按 §8 口径的事件与资源遥测。

调用次数合同（每帧两只手）
--------------------------
  depth_scope=per_hand_roi : YOLO 2 + Depth 2 + MANO 2
  depth_scope=shared_frame : YOLO 2 + Depth 1 + MANO 2
"""

import argparse
import hashlib
import json
import os
import queue
import signal
import sys
import threading
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# 仓库根目录：模型、数据、结果都相对它定位，可用 CLI 参数覆盖
REPO_ROOT = Path(__file__).resolve().parent.parent

ALGORITHM_ID = "x5_simplified_v2"
STAGES = ["yolo", "roi", "depth", "mano", "models", "full"]


def parse_args(defaults=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="", help="JSON 配置；CLI 覆盖项优先")
    ap.add_argument("--source", default="live", choices=["live", "replay", "fixed_two_hand", "reader_fault"])
    ap.add_argument("--stage", default="full", choices=STAGES)
    ap.add_argument("--inject-reader-exception", type=int, default=0, metavar="N",
                    help="故障注入：读取线程取到第 N 帧后抛异常，用于验证线程退出与排空")
    ap.add_argument("--stub-frames", type=int, default=40,
                    help="配合 --source reader_fault：桩相机在失败前能产出多少帧")
    ap.add_argument("--inject-abandon-depth", type=int, default=0, metavar="PAIR_ID",
                    help="故障注入：在第 PAIR_ID 帧故意不取深度结果且不回收")
    ap.add_argument("--inject-abandon-last", action="store_true",
                    help="故障注入：在测量窗口关闭后的最后一帧放弃取深度结果，"
                         "使关闭时该任务仍在执行，从而触发 WaitTaskDone 超时分支")
    ap.add_argument("--close-force-timeout", action="store_true",
                    help="测试钩子：关闭时把所有在跑任务当作等待超时，验证不释放+faulted 分支")
    ap.add_argument("--close-wait-ms", type=int, default=2000,
                    help="关闭等待的正数超时；模拟超时请用 --close-force-timeout，0 在 SDK 中表示无限等待")
    ap.add_argument("--inject-finisher-exception", type=int, default=0, metavar="PAIR_ID",
                    help="故障注入：在第 PAIR_ID 帧的收尾阶段抛异常，用于验证异常路径的资源回收")
    ap.add_argument("--window", type=int, default=2,
                    help="帧级流水窗口：2=方案 §6.2 的默认测量配置；1=串行（低延迟对照）"
                         "让 BPU 计算与 CPU 手部链重叠")
    ap.add_argument("--depth-backend", default="dstereo", choices=["dstereo", "lightstereo"],
                    help="深度后端：dstereo=板端既有 DStereoV2.4（回退方案）；lightstereo=方案 §3.1 首选（独立 adapter，输入 RGB NHWC）")
    ap.add_argument("--lightstereo-bin",
                    default=str(REPO_ROOT / "models/depth/lightstereo_midas_640x352.bin"))
    ap.add_argument("--depth-scope", default="per_hand_roi",
                    choices=["per_hand_roi", "shared_frame"])
    ap.add_argument("--frame-window", type=int, default=2)
    ap.add_argument("--warmup-seconds", type=float, default=10.0)
    ap.add_argument("--duration-seconds", type=float, default=60.0)
    ap.add_argument("--stream", type=int, default=0, help="完整流水线网页预览端口；0 关闭")
    ap.add_argument("--stream-host", default="0.0.0.0")
    ap.add_argument("--preview-fps", type=float, default=5.)
    ap.add_argument("--preview-eye-width", type=int, default=480)
    ap.add_argument("--preview-quality", type=int, default=70)
    ap.add_argument("--output", default="")
    ap.add_argument("--yolo-bin", default=str(REPO_ROOT / "models/yolo/detector_headsplit320_nv12.bin"))
    ap.add_argument("--anchors", default=str(REPO_ROOT / "models/yolo/anchors320.npz"))
    ap.add_argument("--depth-bin", default=str(REPO_ROOT / "models/depth/DStereoV2.4_int16.bin"))
    ap.add_argument("--mano-bin", default="")
    ap.add_argument("--mano-assets", default="")
    ap.add_argument("--prior", default="")
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.45)
    ap.add_argument("--cam-mask", type=int, default=3)
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--height", type=int, default=540)
    ap.add_argument("--raw-width", type=int, default=1920)
    ap.add_argument("--raw-height", type=int, default=1080)
    ap.add_argument("--cv-threads", type=int, default=2)
    ap.add_argument("--yolo-slots", type=int, default=4)
    ap.add_argument("--depth-slots", type=int, default=2)
    ap.add_argument("--mano-slots", type=int, default=2)
    ap.add_argument("--roi-expand", type=float, default=1.5)
    ap.add_argument("--roi-margin", type=float, default=64.0)
    ap.add_argument("--max-hands", type=int, default=2)
    ap.add_argument("--bridge", default="")
    ap.add_argument("--record-pairs", type=int, default=40)
    ap.add_argument("--replay-bundle", default="",
                    help="已录制的双目帧包（.npz）：存在则直接加载，不再现场录制")
    ap.add_argument("--replay-hz", type=float, default=30.0)
    ap.add_argument("--save-samples", type=int, default=0)
    ap.add_argument("--stop-readers-after-load", action="store_true",
                    help="replay 载入后停掉 reader 线程（诊断 E1：量化空转 reader 的 CPU 成本）")
    ap.add_argument("--io-account", action="store_true",
                    help="诊断 E3：用 getrusage 统计每次 wait 期间进程烧掉的 CPU 与等待墙钟"
                         "（区分用户态自旋等待 vs 真计算）")
    ap.add_argument("--serial-submit", action="store_true",
                    help="诊断 X2：YOLO 改为 submit(L)->wait(L)->submit(R)->wait(R)，"
                         "把同时在飞的推理数从 2 降到 1")
    ap.add_argument("--no-gc", action="store_true",
                    help="诊断 X6：关闭分代 GC（生产入口一直这么做）")
    ap.add_argument("--no-events", action="store_true",
                    help="诊断 X7：不写 events.jsonl（只看事件/JSON 序列化的 CPU 成本）")
    ap.add_argument("--load-all-engines", action="store_true",
                    help="诊断 Y：即使 stage 用不到，也把 yolo/depth/mano 三个引擎全部加载"
                         "（分离\"引擎被加载\"与\"引擎被使用\"对 CPU 的影响）")
    ap.add_argument("--full-decode", action="store_true",
                    help="A/B：恢复旧的整图视差解码（76 ms），用于和 patch 解码对照")
    ap.add_argument("--solver-impl", default="v2", choices=["v2", "v1", "ref"],
                    help="rigid-root 实现：v2=修正版（默认），v1=旧向量化版，ref=逐点循环版")
    ap.add_argument("--solver-ref", action="store_true",
                    help="(历史别名) 等价于 --solver-impl ref")
    ap.add_argument("--packed-runtime", action="store_true",
                    help="诊断 Z：三个模型用一次 hbDNNInitializeFromFiles 加载、共享一个 packed handle，"
                         "而不是每个模型各自初始化一个 runtime")
    ap.add_argument("--run-id", default="")
    ap.add_argument("--cpu-thread-diagnostics", action="store_true")
    ap.add_argument("--timeline", action="store_true", help="stream diagnostic spans; disabled for acceptance")
    ap.add_argument("--reuse-inputs", action="store_true")
    ap.add_argument("--numpy-workspace", action="store_true")
    ap.add_argument("--root-backend", choices=["python", "native"], default="python")
    ap.add_argument("--mano-cpu-backend", choices=["python", "native"], default="python")
    ap.add_argument("--early-depth-submit", action="store_true")
    ap.add_argument("--overlap-inputs", action="store_true")
    if defaults:
        ap.set_defaults(**defaults)
    return ap.parse_args()


def put_drop_old(q, item):
    try:
        q.put_nowait(item)
        return True
    except queue.Full:
        pass
    try:
        q.get_nowait()
    except queue.Empty:
        pass
    try:
        q.put_nowait(item)
        return True
    except queue.Full:
        return False


class LatestSlot(object):
    """容量 1 的"最新帧"槽：放入新帧时旧帧被丢弃（计入 drop），不排队、不补发。"""

    def __init__(self, window=None):
        self._d = None
        self._cv = threading.Condition()
        self.window = window
        self.released = self.dropped = self.consumed = 0

    def _inside(self, item):
        return bool(item and self.window and self.window[0] <= item.get("sched_ns", -1) < self.window[1])

    def snapshot(self):
        with self._cv:
            pending = int(self._inside(self._d))
            return {"released": self.released, "dropped": self.dropped,
                    "consumed": self.consumed, "pending": pending,
                    "balanced": self.released == self.dropped + self.consumed + pending}

    def put(self, item, bump=None):
        with self._cv:
            dropped = 1 if self._d is not None else 0
            self.dropped += int(self._inside(self._d))
            self.released += int(self._inside(item))
            self._d = item
            self._cv.notify()
        if dropped and bump is not None:
            bump("replay_slot_dropped")
        return dropped

    def get(self, timeout=0.5):
        deadline = time.monotonic() + timeout
        with self._cv:
            while self._d is None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None
                self._cv.wait(remaining)
            d = self._d
            self.consumed += int(self._inside(d))
            self._d = None
            return d

    def wake(self):
        with self._cv:
            self._cv.notify_all()

def main(defaults=None):
    args = parse_args(defaults)
    if args.window < 1:
        raise ValueError("--window must be positive")
    if args.stream < 0 or args.stream > 65535:
        raise ValueError("--stream must be 0 (disabled) or a valid TCP port")
    if args.stream and args.stage != "full":
        raise ValueError("complete geometry preview requires --stage full")
    if args.close_wait_ms <= 0:
        raise ValueError("--close-wait-ms must be positive; use --close-force-timeout for injection")
    if args.solver_ref:
        args.solver_impl = "ref"
    if args.root_backend == "native" and args.solver_impl != "v2":
        raise ValueError("native backend implements v2 only")
    if args.overlap_inputs:
        args.early_depth_submit = True
        if args.serial_submit:
            raise ValueError("overlap inputs requires paired asynchronous YOLO submission")
    if args.early_depth_submit and (args.depth_scope != "shared_frame" or args.depth_backend != "dstereo"):
        raise ValueError("early depth experiment requires shared-frame DStereo NV12")
    # 流水线窗口越大，同时在处理的帧越多 -> 每个引擎需要的槽位也越多。
    # 槽位不足会让 try_submit 返回 None（表现为 mano_fail/depth_fail），必须自动放宽。
    if args.window > 1:
        args.yolo_slots = max(args.yolo_slots, 2 * args.window)
        args.depth_slots = max(args.depth_slots, args.window * (2 if args.depth_scope == "per_hand_roi" else 1))
        args.mano_slots = max(args.mano_slots, 2 * args.window)
    run_id = args.run_id or time.strftime("run_%Y%m%d_%H%M%S")
    out_dir = Path(args.output or (REPO_ROOT / "results" / run_id))
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = vars(args).copy()
    if args.config and Path(args.config).is_file():
        with open(args.config) as f:
            for k, v in json.load(f).items():
                if k not in cfg or cfg.get(k) in (None, "", 0):
                    cfg[k] = v
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2))

    log = open(out_dir / "run.log", "w", buffering=1)

    def say(*parts):
        msg = " ".join(str(p) for p in parts)
        print(msg, flush=True)
        log.write(msg + "\n")

    from perf_pipeline.telemetry import EventWriter, ResourceMonitor, StageStats, Timeline
    from perf_pipeline.admission import FrameGate, TrackedEngine
    from perf_pipeline.cpu_budget import summarize_cpu
    from perf_pipeline import geometry as geo
    from perf_pipeline.model_adapters import (DepthAdapter, LightStereoAdapter, ManoAdapter, YoloAdapter,
                                              crop_resize_nv12, mirror_nv12,
                                              resize_nv12_full, FrameBuffers)
    import hbrt_engine_perf

    events = EventWriter(str(out_dir / "events.jsonl"))
    trace_writer = EventWriter(str(out_dir / "timeline.jsonl")) if args.timeline else None
    trace = Timeline(trace_writer)
    if args.no_events:
        # 诊断 X7：保留接口但不落盘，用于分离"事件序列化/写盘"的 CPU 成本
        events.put = lambda rec: True
    resmon = ResourceMonitor(events, 1.0, resources_path=str(out_dir / "resources.jsonl"),
                             threads=args.cpu_thread_diagnostics)
    if args.no_gc:
        import gc as _gc
        _gc.disable()
        say("[diag] gc disabled (X6)")

    try:
        import cv2
        cv2.setNumThreads(max(1, args.cv_threads))
    except ImportError:
        cv2 = None

    packed_rt = None
    packed_names = []
    if args.packed_runtime:
        # 三个模型文件一次加载、共享一个 packed handle（诊断 Z）
        packed_rt = hbrt_engine_perf.PackedRuntime(
            [args.yolo_bin, args.depth_bin, args.mano_bin])
        packed_names = packed_rt.model_names()
        say("[engine] packed runtime:", packed_names)
    if packed_rt is not None:
        yolo_engine = hbrt_engine_perf.Engine(packed_rt, packed_names[0], args.yolo_slots)
    else:
        yolo_engine = hbrt_engine_perf.Engine(args.yolo_bin, slots=args.yolo_slots)
    z = np.load(args.anchors)
    anchor = z["anchor"].reshape(2, -1).astype(np.float32)
    stride = z["stride"].reshape(-1).astype(np.float32)
    z.close()
    yolo = YoloAdapter(yolo_engine, anchor, stride)
    say("[engine] yolo", args.yolo_bin, "slots", yolo_engine.slots)

    depth_engine = depth = None
    if args.stage in ("depth", "models", "full") or args.load_all_engines:
        _depth_bin = args.lightstereo_bin if args.depth_backend == "lightstereo" else args.depth_bin
        if packed_rt is not None and _depth_bin == args.depth_bin:
            depth_engine = hbrt_engine_perf.Engine(packed_rt, packed_names[1], args.depth_slots)
        else:
            depth_engine = hbrt_engine_perf.Engine(_depth_bin, slots=args.depth_slots)
        if args.depth_backend == "lightstereo":
            depth = LightStereoAdapter(depth_engine)
        else:
            depth = DepthAdapter(depth_engine)
        say("[engine] depth", _depth_bin, "backend", depth.backend_id,
            "in %dx%d" % (depth.in_w, depth.in_h),
            "ch", depth.ch, "out %dx%d" % (depth.out_w, depth.out_h),
            "scale_h", depth.scale_h)

    mano_engine = mano = mano_model = None
    if args.stage in ("mano", "models", "full") or args.load_all_engines:
        if packed_rt is not None:
            mano_engine = hbrt_engine_perf.Engine(packed_rt, packed_names[2], args.mano_slots)
        else:
            mano_engine = hbrt_engine_perf.Engine(args.mano_bin, slots=args.mano_slots)
        mano = ManoAdapter(mano_engine)
        if args.mano_assets:
            from perf_pipeline.mano_cpu import load_mano
            mano_model = load_mano(args.mano_assets)
            if args.mano_cpu_backend == "native":
                if args.numpy_workspace:
                    raise ValueError("native MANO and NumPy workspace are separate candidates")
                from perf_pipeline.native_geometry import NativeMano
                mano_model = NativeMano(Path(args.mano_assets)/"mano_right.npz", Path(args.mano_assets)/"mano_mapping.npz")
            if args.numpy_workspace:
                mano_model.enable_workspace()
            if args.timeline:
                mano_model.timeline = trace
            say("[mano] cpu model loaded", args.mano_assets)
        if args.load_all_engines:
            say("[diag] all three engines loaded (Y); stage=%s uses a subset" % args.stage)

    gate = FrameGate(args.window)
    input_pool = FrameBuffers(args.window) if args.reuse_inputs else None

    def release_frame(lease, drain):
        # Return buffers under the gate lock before waking a new producer.
        # A fault retains both the frame and its storage until process exit.
        return gate.release(lease, drain=drain,
                            on_release=(lambda: input_pool.release(lease)) if input_pool else None)

    def input_buffer(name, h, w):
        if input_pool is None:
            return None
        return input_pool.array(tl.input_slot, name, (h * 3 // 2, w))

    def prepare_shared_depth(item_l, item_r):
        return (
            trace.call("depth_input_left", resize_nv12_full, item_l["full"], args.height, args.width,
                       depth.in_w, depth.in_h, out=input_buffer("depth_l", depth.in_h, depth.in_w)),
            trace.call("depth_input_right", resize_nv12_full, item_r["full"], args.height, args.width,
                       depth.in_w, depth.in_h, out=input_buffer("depth_r", depth.in_h, depth.in_w)))

    def submit_shared_depth(inputs):
        tok = depth.submit(inputs[0], inputs[1])
        if tok is not None:
            depth.stats.submit += 1
            bump("depth_calls")
            bump("tokens_submitted", 2)  # retain legacy counter convention; ledger is authoritative
        return tok
    yolo_engine = TrackedEngine(yolo_engine, "yolo", gate, trace if args.timeline else None)
    yolo.engine = yolo_engine
    if depth_engine is not None:
        depth_engine = TrackedEngine(depth_engine, "depth", gate, trace if args.timeline else None)
        depth.engine = depth_engine
    if mano_engine is not None:
        mano_engine = TrackedEngine(mano_engine, "mano", gate, trace if args.timeline else None)
        mano.engine = mano_engine

    from online_matching import HandTracker, EpipolarPrior
    from roi_center_depth import hand_center_2d, _rect
    from capture_calib_frames import StereoCamera, DEFAULT_BRIDGE
    from run_yolo_headsplit_live import letterbox_nv12, postprocess

    prior = None
    if args.prior and Path(args.prior).is_file():
        prior = EpipolarPrior.from_json(json.load(open(args.prior)))
    tracker = HandTracker(prior)
    camera = geo.PerfCamera(json.loads(json.dumps(geo.DEFAULT_CAMERA)))
    ema = geo.EmaFilter()
    root_workspace = {} if args.numpy_workspace else None
    cam_cfg_hash = "%08x" % (abs(hash(json.dumps(geo.DEFAULT_CAMERA, sort_keys=True))) & 0xffffffff)

    stop = threading.Event()
    rel_stop = threading.Event()
    q_l = queue.Queue(maxsize=1)
    q_r = queue.Queue(maxsize=1)

    def make_reader(cam, cam_id, q):
        W, H = args.width, args.height
        reader_frames = [0]
        while not stop.is_set():
            if q.full():
                time.sleep(0.002)
                continue
            try:
                if args.inject_reader_exception and reader_frames[0] >= args.inject_reader_exception:
                    raise RuntimeError("injected reader failure (eye %d)" % cam_id)
                view = cam.get_nv12_view(cam_id)
                cap_ns = time.monotonic_ns()
                lb, r, dx, dy = letterbox_nv12(view, W, H, args.imgsz)
                # VIO may expose a flat byte buffer; adapters require a 2D NV12 view.
                full = np.array(view, dtype=np.uint8, copy=True).reshape(H * 3 // 2, W)
            except Exception as e:  # noqa: BLE001
                bump("reader_exceptions")
                bump("reader_exception_eye%d" % cam_id)
                say("[reader] 异常退出 eye=%d: %r" % (cam_id, e))
                return
            reader_frames[0] += 1
            put_drop_old(q, {"lb": lb, "full": full, "meta": (r, dx, dy), "capture_ns": cap_ns})

    cam = None
    bridge = args.bridge or DEFAULT_BRIDGE
    # replay + 已有片段时完全不需要相机；此时打开相机会让测量依赖相机就绪状态
    # （板子刚重启、ISP 未起时会直接崩，且与本次测量无关）。
    _bundle_ready = bool(args.replay_bundle and Path(args.replay_bundle).is_file())
    need_camera = (args.source in ("live", "reader_fault")) or (not _bundle_ready)
    reader_threads = []
    if args.source == "reader_fault":
        # 桩相机：不接触硬件，只验证读取线程异常后的退出与排空行为
        class _StubCam(object):
            def __init__(self, fail_after):
                self.n = 0
                self.fail_after = fail_after

            def get_nv12_view(self, eye):
                self.n += 1
                if self.n > self.fail_after:
                    raise RuntimeError("stub camera failure after %d frames" % self.fail_after)
                return np.zeros(args.height * args.width * 3 // 2, np.uint8)

            def get_nv12(self, eye):
                return self.get_nv12_view(eye)

            def close(self):
                pass

        cam = _StubCam(args.stub_frames)
        say("[run] 桩相机模式：%d 帧后读取线程将抛异常" % args.stub_frames)
    elif need_camera:
        # 相机走 libimax219_bridge.so（厂商 VIO 通路），不产生 /dev/video* 节点，
        # 因此不能用 V4L2 设备是否存在来判断相机是否可用。
        cam = StereoCamera(args.raw_width, args.raw_height, args.width, args.height,
                           args.cam_mask, bridge).open()
        for _ in range(10):
            cam.get_nv12(0)
            cam.get_nv12(1)
    else:
        say("[run] replay 片段已就绪：不打开相机、不启动读取线程")

    def _graceful(signum, frame):
        # Do not raise across a native submit/wait return: the SDK may already
        # have completed/released a token before Python ownership is updated.
        gate.fail("interrupted")
    for sig in (getattr(signal, "SIGHUP", signal.SIGTERM), signal.SIGTERM, signal.SIGINT):
        try:
            signal.signal(sig, _graceful)
        except (ValueError, OSError, AttributeError):
            pass

    # ------------------------------------------------------------- counters
    counters = {}
    wcounters = {}
    per_tid = {}
    per_tid_w = {}
    latencies = []
    latencies_src = []
    replay_stats = {}
    stage_ms = {}
    stage_window = {}
    win = {"t0": None, "t1": None}
    state = {"pair_id": 0, "emit": 0}
    lk_cnt = threading.Lock()          # bump/winc/add_stage 会被两个线程同时调用
    tl = threading.local()             # 每帧的"是否属于测量批次"标记

    def cohort_in_window():
        """当前代码所在的帧是否属于测量批次（在 admit 时判定，不再看 bump 的墙钟时刻）。"""
        return bool(getattr(tl, "in_window", False))
    q_jobs = queue.Queue(maxsize=max(1, args.window))
    preview = None  # created inside the run try/finally; no preview work when disabled

    def bump(name, n=1):
        # 窗口归属由帧在 admit 时确定，因此"窗口内进入、排空时才产出"的帧也会计入分子，
        # 不会再出现 hand_results 比 hand_tasks 还多的情况。
        in_win = cohort_in_window()
        with lk_cnt:
            counters[name] = counters.get(name, 0) + n
            if in_win:
                wcounters[name] = wcounters.get(name, 0) + n

    def winc(name, n=1):
        """显式按给定批次标记计数（供供帧线程使用，它不持有帧上下文）。"""
        with lk_cnt:
            wcounters[name] = wcounters.get(name, 0) + n

    def add_stage(name, ms):
        with lk_cnt:
            stage_ms.setdefault(name, StageStats()).add(ms)
            if cohort_in_window():
                stage_window.setdefault(name, StageStats()).add(ms)

    # 读取线程必须在这里启动：bump/add_stage 已经定义，且桩相机与真实相机都覆盖。
    # 早前放在相机分支里导致两个 bug：桩相机模式没有读取线程；异常时 bump 尚未定义。
    if cam is not None:
        for cid in (0, 1):
            t = threading.Thread(target=make_reader,
                                 args=(cam, cid, q_l if cid == 0 else q_r), daemon=True)
            t.start()
            reader_threads.append(t)
        say("[run] 读取线程已启动 (%d 个, cam=%s)"
            % (len(reader_threads), type(cam).__name__))

    def _unpack(arrs):
        return (np.asarray(arrs[0], np.float32).reshape(4, 16, -1),
                np.asarray(arrs[1], np.float32).reshape(2, -1),
                np.asarray(arrs[2], np.float32).reshape(21, 3, -1))

    # ---- 诊断 E3：wait 期间的 CPU 消耗（区分自旋等待与真计算）----
    acct = {}

    def _cpu_s():
        r = os.times()
        return r.user + r.system + r.children_user + r.children_system

    def _record_wait_stats(engine, name):
        """方向文档 §6.1：把一次 wait 拆成 设备等待 / 输出缓存失效 / 输出拷贝 三段。

        注意：这段必须在**任何**返回路径上都执行，不能被 --io-account 的分支跳过。
        """
        try:
            _st = engine.last_wait_stats()
        except Exception:  # noqa: BLE001
            return
        if not _st:
            return
        with lk_cnt:
            for _k, _dst in (("device_wait_ms", "out_wait_%s" % name),
                             ("out_sync_ms", "out_sync_%s" % name),
                             ("out_copy_ms", "out_copy_%s" % name)):
                if _k in _st:
                    stage_ms.setdefault(_dst, StageStats()).add(float(_st[_k]))
                    if cohort_in_window():
                        stage_window.setdefault(_dst, StageStats()).add(float(_st[_k]))

    def timed_wait(engine, tok, name):
        if not args.io_account:
            with trace.span("wait", model=name, token=tok):
                out = engine.wait(tok)
            _record_wait_stats(engine, name)
            bump("tokens_waited")
            return out
        t0 = time.perf_counter()
        c0 = _cpu_s()
        out = engine.wait(tok)
        c1 = _cpu_s()
        _record_wait_stats(engine, name)
        bump("tokens_waited")
        rec = acct.setdefault(name, {"wall_ms": 0.0, "cpu_ms": 0.0, "n": 0})
        rec["wall_ms"] += (time.perf_counter() - t0) * 1e3
        rec["cpu_ms"] += (c1 - c0) * 1e3
        rec["n"] += 1
        return out

    def handle_pair(item_l, item_r, ctx=None):
        trace.context(pair_id=state["pair_id"]+1, in_window=False, prospective=True)
        with trace.span("admission_wait"):
            lease = gate.acquire(measure_t1)
        if lease is None:
            return False
        if input_pool is not None:
            tl.input_slot = input_pool.acquire(lease)
        tl.transferred = False
        tl.abandon = False
        context = dict(ctx or {})
        context["admit_ns"] = time.monotonic_ns()
        try:
            _handle_pair(item_l, item_r, context)
        except Exception as exc:
            bump("producer_exception")
            gate.fail(exc)
            raise
        finally:
            if not tl.transferred:
                bump("tokens_drained", release_frame(lease, drain=not tl.abandon))
        return True

    def _handle_pair(item_l, item_r, ctx=None):
        state["pair_id"] += 1
        pair_id = state["pair_id"]
        t_pair = time.monotonic_ns()
        admit_ns = t_pair if ctx is None else ctx.get("admit_ns", t_pair)
        sched_ns = None if ctx is None else ctx.get("sched_ns")
        # 批次归属：只看 admit 时刻是否落在测量窗口内
        in_win = bool(win["t0"] is not None and admit_ns >= win["t0"]
                      and (win["t1"] is None or admit_ns < win["t1"]))
        tl.in_window = in_win
        trace.context(pair_id=pair_id, in_window=in_win)
        ev = {"kind": "frame", "pair_id": pair_id, "t_admit_ns": admit_ns,
              "admit_ns": admit_ns, "sched_ns": sched_ns, "in_window": in_win,
              "read_end_l": item_l["capture_ns"], "read_end_r": item_r["capture_ns"]}
        bump("admitted_pairs")

        # ---- YOLO ----
        t0 = time.perf_counter()
        if args.serial_submit:
            tokL = yolo.submit(item_l["lb"])
            outL = timed_wait(yolo_engine, tokL, "yolo") if tokL is not None else None
            tokR = yolo.submit(item_r["lb"])
            outR = timed_wait(yolo_engine, tokR, "yolo") if tokR is not None else None
        else:
            tokL = yolo.submit(item_l["lb"])
            tokR = yolo.submit(item_r["lb"])
            outL = outR = None
        t_sub = time.perf_counter()
        shared_prepared = None
        overlapping_pre_ms = 0.
        if args.overlap_inputs and depth is not None and tokL is not None and tokR is not None:
            pre_start = time.perf_counter()
            shared_prepared = prepare_shared_depth(item_l, item_r)
            overlapping_pre_ms = (time.perf_counter()-pre_start)*1e3
            add_stage("depth_preprocess_overlapped", overlapping_pre_ms)
        if args.serial_submit:
            if outL is None or outR is None:
                bump("yolo_fail")
                return
            t_wait = time.perf_counter()
        else:
            if tokL is None or tokR is None:
                if tokL is not None:
                    timed_wait(yolo_engine, tokL, "yolo")
                if tokR is not None:
                    timed_wait(yolo_engine, tokR, "yolo")
                bump("yolo_fail")
                return
            outL = timed_wait(yolo_engine, tokL, "yolo")
            outR = timed_wait(yolo_engine, tokR, "yolo")
            t_wait = time.perf_counter()
        yolo.stats.submit += 2
        yolo.stats.complete += 2
        yolo.stats.wait_ms.extend([(t_wait - t_sub) * 500.0] * 2)
        yolo.stats.submit_ms.extend([(t_sub - t0) * 500.0] * 2)
        bump("yolo_calls", 2)

        bL, sL, cL, kL = postprocess(*_unpack(outL), anchor, stride, args.conf, args.iou)
        bR, sR, cR, kR = postprocess(*_unpack(outR), anchor, stride, args.conf, args.iou)
        t_post = time.perf_counter()
        add_stage("yolo_submit", (t_sub - t0) * 1e3)
        add_stage("yolo_wait", (t_wait - t_sub) * 1e3)
        add_stage("post", (t_post - t_wait) * 1e3)
        bump("yolo_pairs")

        def dets(b, sc, cl):
            return [] if len(b) == 0 else np.column_stack([b, sc[:, None], cl[:, None]]).tolist()

        tracks = tracker.update(dets(bL, sL, cL), dets(bR, sR, cR), kL, kR)
        t_match = time.perf_counter()
        add_stage("match", (t_match - t_post) * 1e3)

        # ---- ROI ----
        rois = []
        for tr in tracks or ():
            obs = tr.get("observed") or {}
            if not (obs.get("L") and obs.get("R")):
                continue
            centers, bbox_centers, n_kp, side, ok = {}, {}, {}, 0.0, True
            for e, meta, box, kp in (("L", item_l["meta"], tr.get("boxL"), tr.get("kpL")),
                                     ("R", item_r["meta"], tr.get("boxR"), tr.get("kpR"))):
                if box is None:
                    ok = False
                    break
                cx, cy, n = hand_center_2d(kp, box, 0.3)
                r, dx, dy = meta
                if cx is None or r <= 0:
                    ok = False
                    break
                centers[e] = ((cx - dx) / r, (cy - dy) / r)
                # 下一阶段方向文档 §3.1：深度采样中心 = 手部框中心（连续像素边界）
                # 掌心中心仅用于定位 ROI 窗口，二者分别记录，不混用
                bbox_centers[e] = (((box[0] + box[2]) * 0.5 - dx) / r,
                                   ((box[1] + box[3]) * 0.5 - dy) / r)
                n_kp[e] = n
                side = max(side, (box[2] - box[0]) / r, (box[3] - box[1]) / r)
            if not ok or len(centers) != 2 or side <= 0:
                continue
            win_size = side * args.roi_expand + args.roi_margin
            lx, ly, lw = _rect(*centers["L"], win_size, args.width, args.height)
            rx, ry, rw = _rect(*centers["R"], win_size, args.width, args.height)
            rois.append({"tid": tr.get("tid"), "is_right": tr.get("is_right"),
                         "score": tr.get("score"), "centers": centers,
                         "bbox_centers": bbox_centers, "side": side,
                         "winL": (lx, ly, lw), "winR": (rx, ry, rw),
                         "kpL": tr.get("kpL"), "kpR": tr.get("kpR")})
        rois.sort(key=lambda r: (-(r["score"] or 0.0), r["tid"]))
        if len(rois) > args.max_hands:
            bump("rejected_multi_hand", len(rois) - args.max_hands)
            rois = rois[:args.max_hands]
        if not rois:
            bump("empty_frames")
        else:
            bump("hand_tasks", len(rois))
            bump("frames_with_hands")
        t_roi = time.perf_counter()
        add_stage("roi_center_window", (t_roi - t_match) * 1e3)

        if args.stage in ("yolo", "roi"):
            _emit(ev, rois, [])
            return

        # ---- 预处理 ----
        depth_pairs = []
        shared_inputs = None
        depth_tokens = []
        depth_submitted_early = False
        if args.stage in ("depth", "models", "full"):
            if args.depth_scope == "shared_frame":
                if rois:
                    shared_inputs = shared_prepared if shared_prepared is not None else prepare_shared_depth(item_l, item_r)
            else:
                for roi in rois:
                    lx, ly, lw = roi["winL"]
                    rx, ry, rw = roi["winR"]
                    depth_pairs.append((
                        crop_resize_nv12(item_l["full"], args.height, args.width, lx, ly, lw, lw,
                                         depth.in_w, depth.in_h),
                        crop_resize_nv12(item_r["full"], args.height, args.width, rx, ry, rw, rw,
                                         depth.in_w, depth.in_h)))
        if args.early_depth_submit and shared_inputs is not None:
            start = time.perf_counter()
            depth_tokens.append(submit_shared_depth(shared_inputs))
            depth_submitted_early = True
            add_stage("depth_early_submit", (time.perf_counter()-start)*1e3)
        mano_inputs = []
        if args.stage in ("mano", "models", "full"):
            for hand_index, roi in enumerate(rois):
                lx, ly, lw = roi["winL"]
                img = trace.call("mano_crop", crop_resize_nv12, item_l["full"], args.height, args.width, lx, ly, lw, lw,
                                 mano.in_w, mano.in_h, out=input_buffer("mano_%d" % hand_index, mano.in_h, mano.in_w))
                mirrored = (roi["is_right"] == 0)
                if mirrored:
                    img = trace.call("mano_mirror", mirror_nv12, img, mano.in_h, mano.in_w,
                                     out=input_buffer("mirror_%d" % hand_index, mano.in_h, mano.in_w))
                roi["mano_mirrored"] = mirrored
                mano_inputs.append(img)
        t_pre = time.perf_counter()
        add_stage("preprocess", (t_pre - t_roi) * 1e3)
        add_stage("preprocess_total_work", (t_pre-t_roi)*1e3+overlapping_pre_ms)

        # ---- 提交 ----
        t_s0 = time.perf_counter()
        if args.stage in ("depth", "models", "full"):
            if args.depth_scope == "shared_frame":
                if shared_inputs is not None and not depth_submitted_early:
                    depth_tokens.append(submit_shared_depth(shared_inputs))
            else:
                for a, b in depth_pairs:
                    tok = depth.submit(a, b)
                    depth_tokens.append(tok)
                    if tok is not None:
                        depth.stats.submit += 1
                        bump("depth_calls")
                        bump("tokens_submitted")
                        bump("tokens_submitted")
        mano_tokens = []
        if args.stage in ("mano", "models", "full"):
            for img in mano_inputs:
                tok = mano.submit(img)
                mano_tokens.append(tok)
                if tok is not None:
                    mano.stats.submit += 1
                    bump("mano_calls")
                    bump("tokens_submitted")
        t_s1 = time.perf_counter()
        add_stage("model_submit", (t_s1 - t_s0) * 1e3)


        # ---- 打包成 job：window>=2 时交给收尾线程，window=1 就地执行 ----
        job = {"ev": ev, "rois": rois, "pair_id": pair_id,
               "lease": gate.local.frame,
               "in_window": in_win,
               "item_l": item_l, "item_r": item_r,
               "depth_tokens": depth_tokens, "mano_tokens": mano_tokens}
        if args.window > 1:
            job["queued_ns"] = time.monotonic_ns()
            q_jobs.put(job)      # 有界队列，满了就阻塞（= 背压，不丢帧）
            tl.transferred = True
            return
        try:
            _finish_frame(job)
        except Exception:
            _drain_job_tokens(job)
            raise

    def _drain_job_tokens(job):
        """异常路径：把该帧已提交但还没取结果的任务逐一收回来，避免槽位永久占用。

        正常情况下 _finish_frame 会取完所有结果；只有中途抛异常才会走到这里。
        """
        waited = job.get("waited") or set()
        drained = 0
        for name, eng, toks in (("depth", depth_engine, job.get("depth_tokens") or []),
                                ("mano", mano_engine, job.get("mano_tokens") or [])):
            for tok in toks:
                if tok is None or (name, tok) in waited:
                    continue
                try:
                    eng.wait(tok)
                    drained += 1
                    bump("tokens_drained")
                    waited.add((name, tok))
                except Exception as exc:  # noqa: BLE001
                    bump("drain_fail")
                    say("[drain] %s token %s 取回失败: %r" % (name, tok, exc))
        job["waited"] = waited
        if drained:
            bump("tokens_drained_after_exception", drained)

    def _finish_frame(job):
        """等待本帧已提交的深度/MANO 结果，跑完 CPU 手部链并 emit。"""
        if args.inject_finisher_exception and job["pair_id"] == args.inject_finisher_exception:
            raise RuntimeError("injected finisher failure (pair_id=%d)" % job["pair_id"])
        ev = job["ev"]
        rois = job["rois"]
        pair_id = job["pair_id"]
        tl.in_window = bool(job.get("in_window"))   # 收尾线程沿用该帧的批次归属
        trace.context(pair_id=pair_id, in_window=tl.in_window)
        if trace_writer is not None and "queued_ns" in job:
            trace_writer.put({"kind": "span", "stage": "finish_queue", "pair_id": pair_id,
                              "in_window": tl.in_window, "start_ns": job["queued_ns"],
                              "end_ns": time.monotonic_ns(), "calling_thread_cpu_ns": None})
        item_l = job["item_l"]
        item_r = job["item_r"]
        depth_tokens = job["depth_tokens"]
        mano_tokens = job["mano_tokens"]
        # 最后一帧触发：窗口已过、但 win["t1"] 还没被主循环写入，说明这是本次运行的收尾帧
        _abandon_last = bool(args.inject_abandon_last and not counters.get("injected_abandon_last")
                             and time.monotonic_ns() > measure_t1)
        if _abandon_last:
            bump("injected_abandon_last")
        if _abandon_last or (args.inject_abandon_depth
                             and job["pair_id"] == args.inject_abandon_depth):
            # 故障注入：完全不取深度结果，并把它标记为"已处理"，让 _drain_job_tokens 也跳过，
            # 这样关闭时该槽位里仍有一个在跑任务，才能验证 release_all 的超时分支。
            bump("injected_abandon_depth")
            job["abandon_depth"] = True
            tl.abandon = True
            job.setdefault("waited", set()).update(("depth", t) for t in job.get("depth_tokens") or []
                                                   if t is not None)

        # ---- 等待 + 解码（wait 与 decode 分开计时：深度解码本身很贵）----
        t_w0 = time.perf_counter()
        raw_depth = []
        for tok in depth_tokens:
            if tok is None:
                bump("depth_fail")
                raw_depth.append(None)
                continue
            if job.get("abandon_depth"):
                raw_depth.append(None)      # 故障注入：故意不取结果，让任务留在引擎里
                bump("tokens_abandoned")
                continue
            raw_depth.append(timed_wait(depth_engine, tok, "depth"))
            job.setdefault("waited", set()).add(("depth", tok))
            depth.stats.complete += 1
        t_w1 = time.perf_counter()
        add_stage("depth_wait", (t_w1 - t_w0) * 1e3)
        # 默认走 patch 解码（只解需要的 5x5）；--full-decode 恢复旧的整图解码做 A/B
        if args.full_decode:
            disp_maps = [None if r is None else depth.decode(r) for r in raw_depth]
        else:
            disp_maps = raw_depth
        t_dd = time.perf_counter()
        add_stage("depth_decode", (t_dd - t_w1) * 1e3)

        t_m0 = time.perf_counter()
        raw_mano = []
        for tok in mano_tokens:
            if tok is None:
                bump("mano_fail")
                raw_mano.append(None)
                continue
            raw_mano.append(timed_wait(mano_engine, tok, "mano"))
            job.setdefault("waited", set()).add(("mano", tok))
            mano.stats.complete += 1
        t_m1 = time.perf_counter()
        add_stage("mano_wait", (t_m1 - t_m0) * 1e3)
        params = []
        for outs in raw_mano:
            params.append(None if outs is None else mano.decode(outs))
        t_md = time.perf_counter()
        add_stage("mano_decode", (t_md - t_m1) * 1e3)

        hand_records = []
        hand_failures = []
        preview_hands = []
        if args.stage in ("models", "full"):
            for k, roi in enumerate(rois):
                rec = {"tid": roi["tid"], "is_right": roi["is_right"], "pair_id": pair_id,
                       "depth_scope": args.depth_scope,
                       "window_l": list(roi["winL"]), "window_r": list(roi["winR"]),
                       "planned": True, "submitted": True,
                       "completed": False, "success": False}
                lx, ly, lw = roi["winL"]
                # 采样坐标与视差尺度必须与输入合同一致：
                #   per_hand_roi：窗口变换 (center-lx)*W/lw，尺度 W/lw，左右裁剪偏移 = 窗口原点
                #   shared_frame：全图直接 resize，尺度 640/960、352/540，左右偏移均为 0
                if args.depth_scope == "per_hand_roi":
                    draw = disp_maps[k] if k < len(disp_maps) else None
                    sx = depth.in_w / float(lw)
                    px = (roi["centers"]["L"][0] - lx) * depth.in_w / float(lw)
                    py = (roi["centers"]["L"][1] - ly) * depth.in_h / float(lw)
                    x0_l, x0_r = lx, roi["winR"][0]
                    depth_task_failed = (k >= len(depth_tokens)) or (depth_tokens[k] is None)
                else:
                    draw = disp_maps[0] if disp_maps else None
                    sx = depth.out_w / float(args.width)
                    px = roi["centers"]["L"][0] * depth.out_w / float(args.width)
                    py = roi["centers"]["L"][1] * depth.out_h / float(args.height)
                    x0_l = x0_r = 0
                    depth_task_failed = (not depth_tokens) or (depth_tokens[0] is None)
                rec["depth_sample_source"] = "palm_center"
                rec["depth_sample_px_in_image"] = list(roi["centers"]["L"])
                rec["palm_center_px_in_image"] = list(roi["centers"]["L"])
                rec["bbox_center_px_in_image"] = list(roi["bbox_centers"]["L"])
                rec["bbox_vs_palm_offset_px"] = [
                    roi["bbox_centers"]["L"][0] - roi["centers"]["L"][0],
                    roi["bbox_centers"]["L"][1] - roi["centers"]["L"][1]]
                rec["crop_transform"] = {"scope": args.depth_scope, "sx": sx,
                                         "x0_left": x0_l, "x0_right": x0_r,
                                         "sample_uv_model": [px, py]}
                if depth_task_failed:
                    rec["depth_inference_failed"] = True
                    rec["depth_numeric_valid"] = False
                elif draw is not None:
                    d_px, dinfo = (depth.sample_center(draw, px, py) if args.full_decode
                                   else depth.sample_from_raw(draw, px, py))
                    rec["disparity_model_px"] = d_px
                    rec.update(dinfo)
                    bump("depth_samples")
                    if dinfo.get("depth_numeric_valid"):
                        bump("depth_numeric_valid")
                else:
                    rec["depth_numeric_valid"] = False
                p = params[k] if k < len(params) else None
                if p is None:
                    # 模型没给参数 = 这只手没有结果，**不能**计入 hand_records
                    rec["fail_reason"] = ("depth_inference_failed" if depth_task_failed
                                          else "mano_inference_failed")
                    bump("hand_fail")
                    hand_failures.append({"tid": roi["tid"], "reason": rec["fail_reason"]})
                    continue
                if depth_task_failed:
                    # 深度推理没成功执行：不能退回默认深度继续算完再记 success。
                    # 与"推理完成但数值无效"区分开——后者允许回退并记 geometry_fallback。
                    rec["fail_reason"] = "depth_inference_failed"
                    bump("hand_fail")
                    hand_failures.append({"tid": roi["tid"], "reason": rec["fail_reason"]})
                    continue
                parts = ManoAdapter.split_params(p)
                zinfo = geo.disparity_to_z_proxy(rec.get("disparity_model_px"), sx=sx,
                                                 x0_left=x0_l, x0_right=x0_r,
                                                 camera=camera)
                rec.update(zinfo)
                if zinfo["geometry_fallback"]:
                    bump("geometry_fallback")
                    bump("fallback_" + str(zinfo.get("fallback_reason")))
                if mano_model is None:
                    rec["fail_reason"] = "mano_cpu_unavailable"
                    bump("hand_fail")
                    hand_failures.append({"tid": roi["tid"], "reason": rec["fail_reason"]})
                    continue
                mirrored = bool(roi.get("mano_mirrored"))
                t_f1a = time.perf_counter()
                trace.context(pair_id=pair_id, hand_id=roi["tid"], in_window=tl.in_window)
                _v, joints = trace.call("mano_forward_1", mano_model.forward, beta=parts["beta"], ang=parts["ang"],
                                                wrist_relative=True)
                if mirrored:
                    # 左手：网络输入被镜像成右手规范域，几何必须做同样的反射恢复
                    joints = mano_model.mirror_points(joints)
                t_f1b = time.perf_counter()
                add_stage("mano_forward_1", (t_f1b - t_f1a) * 1e3)
                bump("mano_forward_count")
                c_local = mano_model.hand_center(joints)
                # 反投影必须与深度采样点一致 -> 用框中心
                Pc = camera.backproject(roi["centers"]["L"][0],
                                        roi["centers"]["L"][1],
                                        zinfo["z_proxy_m"])
                R0 = mano_model.root_rotation_matrix(parts["rvec"])
                if mirrored:
                    R0 = mano_model.mirror_rotation(R0)
                t_init = Pc - R0 @ c_local
                obs_uv, obs_score, obs_valid = {}, {}, {}
                for e, kp, meta in (("L", roi["kpL"], item_l["meta"]),
                                    ("R", roi["kpR"], item_r["meta"])):
                    r, dx, dy = meta
                    kp = np.asarray(kp if kp is not None else np.zeros((21, 3)), np.float32)
                    obs_uv[e] = np.stack([(kp[:, 0] - dx) / r, (kp[:, 1] - dy) / r], axis=1)
                    obs_score[e] = kp[:, 2].astype(np.float64)
                    obs_valid[e] = kp[:, 2] > 0.3
                t_s0 = time.perf_counter()
                _solver = {"v2": geo.solve_rigid_root_v2,
                           "v1": geo.solve_rigid_root,
                           "ref": geo._solve_rigid_root_ref}[args.solver_impl]
                if args.root_backend == "native":
                    from perf_pipeline.native_geometry import solve_root
                    _solver = solve_root
                R, tt, sinfo = trace.call("rigid_root", _solver, camera, joints, obs_uv, obs_score,
                                       obs_valid, R0=R0, t0=t_init,
                                       **({"workspace": root_workspace, "timeline": trace if args.timeline else None}
                                          if args.solver_impl == "v2" else {}))
                t_s1 = time.perf_counter()
                add_stage("rigid_root", (t_s1 - t_s0) * 1e3)
                solver_ok = bool(sinfo["solver_attempted"] and not sinfo["solver_failed"]
                                 and sinfo["solver_iterations"] >= 3)
                bump("solver_executed" if solver_ok else "solver_skipped")
                rec.update(sinfo)
                t_fa = time.perf_counter()
                st, reset = trace.call("filter", ema.update, roi["tid"], time.monotonic(), tt,
                                       geo.log_so3(R), parts["ang"], parts["beta"],
                                       roi["is_right"])
                bump("filter_updates")
                # 最终几何：与求解同一约定（腕相对 + 左手反射 + 滤波后的根）
                verts2, joints2 = trace.call("mano_forward_2", mano_model.forward, beta=st["beta"], ang=st["ang"],
                                                     wrist_relative=True)
                Rf = geo.exp_so3(st["R"])
                if mirrored:
                    # 求解器拿到的关节点已经是左手（反射后）几何，它返回的 R 就是作用在
                    # 该几何上的旋转；这里只需把点反射回去，**不能再反射 R**，否则等于
                    # 把求解结果推翻（F·R·F 作用在 F·P 上得 F·R·P，而不是求解器拟合的姿态）。
                    verts2 = mano_model.mirror_points(verts2)
                    joints2 = mano_model.mirror_points(joints2)
                joints2 = joints2 @ Rf.T + st["t"]
                verts2 = verts2 @ Rf.T + st["t"]
                if preview is not None:
                    preview_hands.append({"tid": roi["tid"], "is_right": roi["is_right"],
                                          "joints": joints2})
                t_fb = time.perf_counter()
                add_stage("filter+mano_forward_2", (t_fb - t_fa) * 1e3)
                bump("mano_forward_count")
                proxy = trace.call("collision_proxy", geo.build_collision_proxy, joints2)
                bump("collision_proxy_built")
                rec.update({
                    "completed": True, "success": True,
                    "filter_updated": True, "filter_reset": reset,
                    "collision_proxy_built": True, "collision_detection_executed": False,
                    "root_translation_init": t_init.tolist(),
                    "root_translation_filtered": st["t"].tolist(),
                    "wrist_world": joints2[0].tolist(),
                    "stereo_geometry_valid": False, "metric_valid": False,
                    "geometry_mode": geo.GEOMETRY_MODE, "algorithm_id": ALGORITHM_ID,
                    "camera_config_hash": cam_cfg_hash,
                    "mano_backend": mano.backend_id,
                    "depth_backend": depth.backend_id if depth is not None else None,
                    # 记录**最终几何实际使用的**参数（滤波后），否则无法重建输出
                    "geometry_source": "filtered",
                    "betas": np.asarray(st["beta"]).tolist(),
                    "joint_rotations": mano_model.joint_rotations(st["ang"]).tolist(),
                    "root_rotation": Rf.tolist(),
                    "root_rotation_raw": R.tolist(),
                    "raw_params": {"betas": parts["beta"].tolist(),
                                   "ang": parts["ang"].tolist(),
                                   "rvec": parts["rvec"].tolist()},
                    "canonical_right": True,
                    "mirrored": mirrored,
                    "wrist_relative": True,
                    "n_spheres": len(proxy["spheres"]), "n_capsules": len(proxy["capsules"]),
                    "raw_params_metadata": {"dims": int(len(p)),
                                            "layout": "scale,trans2,rvec3,beta10,ang23"},
                })
                bump("hand_results")
                per_tid[roi["tid"]] = per_tid.get(roi["tid"], 0) + 1
                if cohort_in_window():
                    per_tid_w[roi["tid"]] = per_tid_w.get(roi["tid"], 0) + 1
                hand_records.append(rec)
            # 只有"该帧所有计划手任务都拿到结果"才算完整帧（方案 §8.2）。
            # 只有"该帧所有计划手任务都 success"才算完整帧。
            # hand_records 只包含成功的手（失败的手在循环里 continue，不进列表），
            # 所以这里比较的是"成功数 vs 计划数"，失败会计入 incomplete_pairs。
            n_ok = sum(1 for r in hand_records if r.get("success"))
            if n_ok == len(rois):
                if len(rois) == 2:
                    bump("two_hand_complete")
                elif len(rois) == 1:
                    bump("single_hand_complete")
                else:
                    bump("empty_complete")
                bump("complete_pairs")
            else:
                bump("incomplete_pairs")
                bump("hand_completed", n_ok)
                bump("hand_planned", len(rois) - n_ok)
        else:
            bump("complete_pairs")
        _emit(ev, rois, hand_records, hand_failures)
        if preview is not None and preview.wants_frame():
            from perf_pipeline.preview import make_snapshot
            try:
                with trace.span("preview_snapshot"):
                    preview.submit(make_snapshot(pair_id, item_l["full"], item_r["full"],
                        rois, preview_hands, camera, args.width, args.height, args.source,
                        meta_l=item_l["meta"], meta_r=item_r["meta"]))
            except Exception as exc:
                # Preview failure cannot drop or abandon already-submitted SDK tokens.
                with preview.cv:
                    preview.error = repr(exc)
                    preview.stopped = True
                    preview.pending = None
                    preview.cv.notify_all()
                say("[preview] snapshot failed:", repr(exc))

    def _emit(ev, rois, hand_records, hand_failures=None):
        now = time.monotonic_ns()
        ev["t_emit_ns"] = now
        ev["n_hands"] = len(rois)
        ev["n_hands_ok"] = sum(1 for r in hand_records if r.get("success"))
        ev["hands"] = hand_records
        if hand_failures:
            ev["hand_failures"] = hand_failures
        # 是否为测量批次：用 admit 时的判定，而不是 emit 时刻
        inside = bool(ev.get("in_window"))
        ev["in_window"] = inside
        if inside:
            state["emit"] += 1
            bump("emitted_in_window")
            # 方案 §8.2：排空期间完成的帧单独统计，不加进窗口 FPS
            _after = (measure_t1 is not None and now >= measure_t1)
            bump("emitted_during_drain" if _after else "emitted_before_t1")
            _all_ok = (len(hand_records) == int(ev.get("n_hands") or 0))
            if _all_ok:
                bump("complete_during_drain" if _after else "complete_before_t1")
                if len(rois) == 2:
                    bump("two_hand_during_drain" if _after else "two_hand_before_t1")
            # admit -> emit：本实现拿到这一帧到产出结果的处理延迟
            lat = (now - ev.get("admit_ns", now)) / 1e6
            latencies.append(lat)
            ev["lat_admit_ms"] = lat
            # scheduled_release -> emit：固定 30 Hz 供帧下的端到端年龄（含排队/迟到）
            if ev.get("sched_ns"):
                src = (now - ev["sched_ns"]) / 1e6
                latencies_src.append(src)
                ev["lat_source_ms"] = src
            if lat > 100.0:
                bump("deadline_miss")
        with trace.span("output_enqueue"):
            events.put(ev)

    # ------------------------------------------------------------------ run
    replay = []
    if args.source in ("replay", "fixed_two_hand"):
        bundle = args.replay_bundle
        if bundle and Path(bundle).is_file():
            zz = np.load(bundle)
            n = int(zz["n"])
            # read each array once: indexing a compressed npz re-decompresses the
            # whole member on every access
            lb_l, full_l, meta_l = zz["lb_l"], zz["full_l"], zz["meta_l"]
            lb_r, full_r, meta_r = zz["lb_r"], zz["full_r"], zz["meta_r"]
            for i in range(n):
                replay.append(({"lb": lb_l[i], "full": full_l[i],
                                "meta": tuple(meta_l[i]), "capture_ns": 0},
                               {"lb": lb_r[i], "full": full_r[i],
                                "meta": tuple(meta_r[i]), "capture_ns": 0}))
            say("[replay] 从 %s 载入 %d 对" % (bundle, len(replay)))
            zz.close()
        else:
            say("[replay] 录制 %d 对双目帧到 RAM ..." % args.record_pairs)
            while len(replay) < args.record_pairs:
                try:
                    a = q_l.get(timeout=3.0)
                    b = q_r.get(timeout=3.0)
                except queue.Empty:
                    break
                replay.append((a, b))
            say("[replay] 已录制 %d 对" % len(replay))
            if bundle and replay:
                np.savez_compressed(
                    bundle, n=len(replay),
                    lb_l=np.stack([r[0]["lb"] for r in replay]),
                    full_l=np.stack([r[0]["full"] for r in replay]),
                    meta_l=np.asarray([r[0]["meta"] for r in replay], np.float32),
                    lb_r=np.stack([r[1]["lb"] for r in replay]),
                    full_r=np.stack([r[1]["full"] for r in replay]),
                    meta_r=np.asarray([r[1]["meta"] for r in replay], np.float32))
                say("[replay] 已保存", bundle)
        if not replay:
            raise SystemExit("replay 没有可用帧")

    # ---- 收尾线程（window>=2）：等待深度/MANO 结果 + CPU 手部链 ----
    finisher = None
    if args.window > 1:
        def _finisher():
            while True:
                job = q_jobs.get()
                try:
                    if job is None:
                        return
                    _finish_frame(job)
                except Exception as exc:  # noqa: BLE001
                    bump("finish_exception")
                    gate.fail(exc)
                    say("[worker] exception:", repr(exc))
                    try:
                        _drain_job_tokens(job)
                    except Exception as exc2:  # noqa: BLE001
                        say("[worker] drain failed:", repr(exc2))
                finally:
                    if job is not None:
                        bump("tokens_drained", release_frame(job["lease"], drain=not job.get("abandon_depth")))
                    q_jobs.task_done()

        finisher = threading.Thread(target=_finisher, daemon=True)
        finisher.start()
        say("[run] window=%d：准备线程 + 收尾线程" % args.window)

    # 计时起点放在录制/载入之后：否则录制期间就把测量窗口走完了
    t_start = time.monotonic_ns()
    measure_t0 = t_start + int(args.warmup_seconds * 1e9)
    measure_t1 = measure_t0 + int(args.duration_seconds * 1e9)
    win.update(t0=measure_t0, t1=measure_t1)

    # ---- 方案 §8.4：manifest.json（可追溯性）----
    def _sha256(path):
        """返回文件的 SHA256；失败时返回错误字符串而不是 None，便于发现清单缺项。"""
        try:
            p_ = Path(str(path))
            if not p_.is_file():
                return "MISSING:" + str(path)
            h = hashlib.sha256()
            with open(str(p_), "rb") as fh:
                while True:
                    blk = fh.read(1 << 20)
                    if not blk:
                        break
                    h.update(blk)
            return h.hexdigest()
        except Exception as exc:  # noqa: BLE001
            return "ERROR:" + repr(exc)

    _src_dir = Path(__file__).resolve().parent
    _code = {}
    for _rel in ("run_hand_pipeline_perf.py", "perf_pipeline/model_adapters.py",
                 "perf_pipeline/geometry.py", "perf_pipeline/mano_cpu.py",
                 "perf_pipeline/telemetry.py", "native/hbrt_engine_perf.cpp"):
        _f = _src_dir / _rel
        if _f.is_file():
            _code[_rel] = _sha256(_f)
    _models = {}
    for _f in (_src_dir / "perf_pipeline").glob("*native*.so"):
        _code[str(_f.relative_to(_src_dir))] = _sha256(_f)
    for _rel in ("native/geometry_native.cpp", "perf_pipeline/native_geometry.py",
                 "perf_pipeline/admission.py", "perf_pipeline/cpu_budget.py"):
        _f = _src_dir / _rel
        if _f.is_file():
            _code[_rel] = _sha256(_f)
    for _name, _path in (("yolo", args.yolo_bin),
                         ("depth", args.lightstereo_bin if args.depth_backend == "lightstereo"
                          else args.depth_bin),
                         ("mano", args.mano_bin)):
        _models[_name] = {"path": str(_path), "sha256": _sha256(_path)}
    _models["mano_assets"] = {"path": args.mano_assets, "files": {
        name: _sha256(Path(args.mano_assets) / name) for name in ("mano_right.npz", "mano_mapping.npz")}}
    _manifest = {
        "algorithm_id": ALGORITHM_ID,
        "run_id": run_id,
        "source_mode": args.source,
        "depth_scope": args.depth_scope,
        "depth_backend": args.depth_backend,
        "pipeline_window": int(args.window),
        "code_sha256": _code,
        "models": _models,
        "runtime": {
            "hbrt": "3.15.55.0", "hobot_dnn": "3.0.9", "model_builder": "1.24.3",
        },
        "hardware": {"board": "RDK X5", "bpu_cores": 1, "cpu": "8x A55", "cpu_max_mhz": 1500},
        "toolchain": {"hb_mapper": "1.24.3", "hbdk_cc": "3.49.15", "onnx": "1.12"},
        "input_contract": {
            "yolo": "NV12 320x320", "depth_dstereo": "2x NV12 352x640",
            "depth_lightstereo": "2x RGB NHWC 352x640, bytes packed as NCHW int8 (v-128)",
            "mano": "NV12 224x224",
        },
        "geometry_mode": geo.GEOMETRY_MODE,
        "camera": geo.DEFAULT_CAMERA,
    }
    (out_dir / "manifest.json").write_text(json.dumps(_manifest, indent=2, default=str))

    say("[run] source=%s stage=%s depth_scope=%s warmup=%.0fs measure=%.0fs" %
        (args.source, args.stage, args.depth_scope, args.warmup_seconds, args.duration_seconds))

    # 诊断 E1：replay 已载入，reader 线程不再有用，停掉它们以量化其 CPU 成本
    if args.stop_readers_after_load and args.source in ("replay", "fixed_two_hand"):
        stop.set()
        time.sleep(0.5)
        say("[diag] readers stopped before measurement (E1)")

    try:
        if args.stream:
            from perf_pipeline.preview import PreviewServer
            if cv2 is None:
                raise RuntimeError("preview requires the existing OpenCV installation")
            preview = PreviewServer(port=args.stream, host=args.stream_host,
                                    fps=args.preview_fps, eye_width=args.preview_eye_width,
                                    quality=args.preview_quality).start()
            say("[preview] http://<板子IP>:%d (full MANO, %.1f FPS max)" %
                (args.stream, args.preview_fps))
        if args.source in ("live", "reader_fault"):
            starved = 0
            while True:
                if gate.fault or time.monotonic_ns() >= measure_t1:
                    break
                try:
                    a = q_l.get(timeout=0.5)
                    b = q_r.get(timeout=0.5)
                except queue.Empty:
                    starved += 1
                    bump("admit_starved")
                    alive = [t.is_alive() for t in reader_threads]
                    if not any(alive):
                        say("[run] 所有读取线程已退出，停止准入（starved=%d）" % starved)
                        break
                    if time.monotonic_ns() > measure_t1:
                        break
                    continue
                now = time.monotonic_ns()
                if win["t0"] is None and now >= measure_t0:
                    win["t0"] = now
                    say("[measure] window open")
                handle_pair(a, b, ctx={"admit_ns": now, "sched_ns": min(a["capture_ns"], b["capture_ns"])})
                if time.monotonic_ns() > measure_t1:
                    if win["t1"] is None:
                        win["t1"] = time.monotonic_ns()
                        say("[measure] window closed")
                    break
        else:
            # 独立按期释放线程：按 30 Hz 时间轴推进，**不补发积压帧**；
            # 主线程只从"容量 1 的最新帧槽"取帧。这样迟到/丢弃都能被计数，
            # 延迟才能拆成 release_lateness 与 admit→emit 两段。
            rel_slot = LatestSlot((measure_t0, measure_t1))
            source_admitted = source_rejected = 0
            rel_state = {"scheduled": 0, "released": 0, "skipped": 0, "dropped": 0,
                         "lateness_ms": [], "t0_ns": None}

            def releaser():
                period_ns = int(1e9 / max(1e-3, args.replay_hz))
                rel_state["t0_ns"] = time.monotonic_ns()
                k = 0
                while not rel_stop.is_set():
                    sched = rel_state["t0_ns"] + k * period_ns
                    now = time.monotonic_ns()
                    if now < sched:
                        time.sleep(min(0.002, (sched - now) / 1e9))
                        continue
                    skipped = 0
                    # 已经错过一个以上释放点：跳过去，不补发
                    while sched + period_ns <= now:
                        sched += period_ns
                        k += 1
                        skipped += 1
                    a, b = replay[k % len(replay)]
                    rel_state["scheduled"] += 1 + skipped
                    rel_state["released"] += 1
                    rel_state["skipped"] += skipped
                    rel_state["lateness_ms"].append((now - sched) / 1e6)
                    # 批次归属按计划释放时刻判定；丢弃与释放用同一判据，才能闭合
                    in_win = bool(win["t0"] is not None and sched >= win["t0"]
                                  and (win["t1"] is None or sched < win["t1"]))
                    dropped = rel_slot.put(
                        {"l": a, "r": b, "sched_ns": sched, "rel_ns": now,
                         "skipped": skipped}, None)
                    rel_state["dropped"] += dropped
                    if in_win:
                        winc("releases_in_window")
                        if dropped:
                            winc("slot_dropped_in_window")
                    k += 1
                rel_slot.wake()

            rel_thread = threading.Thread(target=releaser, daemon=True)
            rel_thread.start()
            while True:
                if gate.fault or time.monotonic_ns() >= measure_t1:
                    break
                item = rel_slot.get(timeout=0.5)
                if item is None:
                    if time.monotonic_ns() > measure_t1:
                        break
                    bump("replay_starved")
                    continue
                now = time.monotonic_ns()
                if win["t0"] is None and now >= measure_t0:
                    win["t0"] = now
                    say("[measure] window open")
                a = dict(item["l"])
                b = dict(item["r"])
                a["capture_ns"] = now          # 准入时刻（不是录制时刻）
                b["capture_ns"] = now
                admitted = handle_pair(a, b, ctx={"admit_ns": now,
                                       "sched_ns": item["sched_ns"],
                                       "release_ns": item["rel_ns"]})
                if measure_t0 <= item["sched_ns"] < measure_t1:
                    source_admitted += int(bool(admitted))
                    source_rejected += int(not admitted)
                if time.monotonic_ns() > measure_t1:
                    if win["t1"] is None:
                        win["t1"] = time.monotonic_ns()
                        say("[measure] window closed")
                    break
            rel_stop.set()
            rel_thread.join(timeout=2.0)
            replay_stats.update({
                "source_cohort": dict(rel_slot.snapshot(), admitted=source_admitted, rejected=source_rejected),
                "scheduled_releases": rel_state["scheduled"],
                "actual_releases": rel_state["released"],
                "skipped_releases": rel_state["skipped"],
                "slot_dropped": rel_state["dropped"],
            })
            if rel_state["lateness_ms"]:
                la = np.asarray(rel_state["lateness_ms"], np.float64)
                replay_stats.update({
                    "release_lateness_ms_p50": float(np.percentile(la, 50)),
                    "release_lateness_ms_p95": float(np.percentile(la, 95)),
                    "release_lateness_ms_max": float(la.max()),
                })
    except KeyboardInterrupt:
        gate.fail("interrupted")
        say("\n[stop] signal")
    except Exception as exc:
        gate.fail(exc)
        say("[run] aborted:", repr(exc))
    finally:
        stop.set()
        now = time.monotonic_ns()
        if win["t0"] is None:
            win["t0"] = t_start
        if win["t1"] is None:
            win["t1"] = now
        # 先把流水线排空（队列里剩下的 job 处理完），再停 reader/releaser
        if finisher is not None:
            q_jobs.put(None)
            finisher.join(timeout=30.0)
            if finisher.is_alive():
                # Do not free resources while a worker still uses them.
                (out_dir / "fatal_shutdown.json").write_text(json.dumps({"reason": "finisher_join_timeout"}))
                os._exit(2)
        stop.set()
        rel_stop.set()
        if preview is not None:
            if not preview.close():
                say("[preview] worker did not exit within timeout")
            if preview.stats()["error"]:
                say("[preview] error:", preview.stats()["error"])
        join_ok = []
        for t in reader_threads:
            t.join(timeout=3.0)
            join_ok.append(not t.is_alive())
        if cam is not None and all(join_ok):
            try:
                cam.close()
            except Exception:  # noqa: BLE001
                pass
        pending_before_close = {name: (eng.pending if eng is not None else None)
                                for name, eng in (("yolo", yolo_engine), ("depth", depth_engine),
                                                  ("mano", mano_engine))}
        slots_before_close = {}
        for _name, _eng in (("yolo", yolo_engine), ("depth", depth_engine), ("mano", mano_engine)):
            if _eng is None:
                continue
            try:
                slots_before_close[_name] = _eng.slot_report()
            except Exception as _exc:  # noqa: BLE001
                slots_before_close[_name] = [{"error": repr(_exc)}]
        close_report = {}
        for _name, _eng in (("yolo", yolo_engine), ("depth", depth_engine), ("mano", mano_engine)):
            if _eng is not None:
                try:
                    _eng.close(args.close_wait_ms, bool(args.close_force_timeout))
                    close_report[_name] = dict(_eng.close_report)
                except Exception as _exc:  # noqa: BLE001
                    # 已经关闭过：close_report 仍在，直接取；否则记录错误
                    _m = {"close_error": repr(_exc)}
                    try:
                        _m.update(dict(_eng.close_report))
                    except Exception:  # noqa: BLE001
                        pass
                    close_report[_name] = _m
        pending = pending_before_close
        engine_faulted = {name: (eng.faulted if eng is not None else None)
                          for name, eng in (("yolo", yolo_engine), ("depth", depth_engine),
                                            ("mano", mano_engine))}
        reader_join = join_ok
        resmon.close()
        events.close()
        if trace_writer is not None:
            trace_writer.close()

    # -------------------------------------------------------------- summary
    dur_s = max(1e-9, (win["t1"] - win["t0"]) / 1e9)
    lat = np.asarray(latencies, np.float64) if latencies else np.zeros(0)
    src = np.asarray(latencies_src, np.float64) if latencies_src else np.zeros(0)
    stage_stats = {}
    for name, stats in stage_ms.items():
        stage_stats[name] = stats.summary()

    def wc_get(name):
        return wcounters.get(name, 0)

    summary = {
        "preview": preview.stats() if preview is not None else {"enabled": False},
        "algorithm_id": ALGORITHM_ID,
        "run_id": run_id,
        "source_mode": args.source,
        "stage": args.stage,
        "depth_scope": args.depth_scope,
        "frame_window": args.frame_window,
        "measure_seconds": dur_s,
        "counters_window": wcounters,
        "counters_total": counters,
        "pending_at_exit": pending,
        "fps": {
            "admitted_pairs_fps": wc_get("admitted_pairs") / dur_s,
            "yolo_pairs_fps": wc_get("yolo_pairs") / dur_s,
            "complete_pairs_fps": wc_get("complete_pairs") / dur_s,
            "two_hand_complete_fps": wc_get("two_hand_complete") / dur_s,
            "depth_calls_s": wc_get("depth_calls") / dur_s,
            "mano_calls_s": wc_get("mano_calls") / dur_s,
            "hand_depth_sample_hz": wc_get("depth_samples") / dur_s,
            "per_tid_result_hz": {str(k): v / dur_s for k, v in per_tid_w.items()},
        },
        "latency_ms": {
            "n": int(lat.size),
            "mean": float(lat.mean()) if lat.size else None,
            "p50": float(np.percentile(lat, 50)) if lat.size else None,
            "p95": float(np.percentile(lat, 95)) if lat.size else None,
            "max": float(lat.max()) if lat.size else None,
            "definition": "admit -> emit（本实现拿到这一帧到产出结果）",
        },
        "source_age_ms": {
            "n": int(src.size),
            "mean": float(src.mean()) if src.size else None,
            "p50": float(np.percentile(src, 50)) if src.size else None,
            "p95": float(np.percentile(src, 95)) if src.size else None,
            "max": float(src.max()) if src.size else None,
            "definition": "scheduled_release -> emit（含释放迟到与排队）",
        },
        "replay_clock": replay_stats,
        "engine_close": close_report,
        "slots_before_close": slots_before_close,
        "lifecycle": {
            "reader_join_ok": reader_join,
            "engine_faulted": engine_faulted,
            "pending_at_exit": pending,
        },
        "stage_ms": stage_stats,
        "stage_window_ms": {k: v.summary() for k, v in stage_window.items()},
        "timeline_dropped": trace_writer.dropped if trace_writer is not None else 0,
        "models": {
            "yolo": yolo.stats.summary(),
            "depth": depth.stats.summary() if depth is not None else None,
            "mano": mano.stats.summary() if mano is not None else None,
        },
        "resource_samples": resmon.samples,
        "resource_sources": resmon.sources,
        "event_dropped": events.dropped,
        "diag_io_account": ({k: {"n": v["n"],
                                 "wait_wall_ms": v["wall_ms"],
                                 "cpu_ms_during_wait": v["cpu_ms"],
                                 "cpu_per_wall": (v["cpu_ms"] / v["wall_ms"]) if v["wall_ms"] else None}
                             for k, v in acct.items()}),
        "diag_stop_readers": bool(args.stop_readers_after_load),
        "diag_serial_submit": bool(args.serial_submit),
        "diag_no_gc": bool(args.no_gc),
        "pipeline_window": int(args.window),
        "depth_backend_requested": args.depth_backend,
        "diag_no_events": bool(args.no_events),
        "diag_full_decode": bool(args.full_decode),
        "diag_solver_ref": bool(args.solver_ref),
        "cv_threads": int(getattr(cv2, "getNumThreads", lambda: 0)()) if cv2 is not None else 0,
        "accuracy_validated": False,
    }

    frames_w = max(1, wc_get("admitted_pairs"))
    hands_w = wc_get("hand_tasks")
    frames_with_hands = wc_get("frames_with_hands")
    hands_per_frame = hands_w / frames_w
    # per_hand_roi submits one depth task per hand; shared_frame submits one per
    # frame that has at least one hand. Compare like with like.
    expected_depth_per_frame = hands_per_frame if args.depth_scope == "per_hand_roi" \
        else (frames_with_hands / frames_w)
    expected_mano_per_frame = hands_per_frame
    depth_per_frame = wc_get("depth_calls") / frames_w
    mano_per_frame = wc_get("mano_calls") / frames_w
    yolo_per_frame = wc_get("yolo_calls") / frames_w
    three_models = depth is not None and mano is not None

    def _close(a, b, tol):
        return abs(a - b) <= tol

    integrity = {
        "yolo_runs": wc_get("yolo_calls") > 0,
        "depth_runs": wc_get("depth_calls") > 0,
        "mano_runs": wc_get("mano_calls") > 0,
        "cpu_chain_runs": wc_get("mano_forward_count") > 0,
        "hands_per_frame": hands_per_frame,
        "calls_per_frame": {"yolo": yolo_per_frame, "depth": depth_per_frame,
                            "mano": mano_per_frame},
        "expected_calls_per_frame": {"yolo": 2.0, "depth": expected_depth_per_frame,
                                     "mano": expected_mano_per_frame},
        "call_ratio_ok": {
            "yolo": _close(yolo_per_frame, 2.0, 0.2),
            "depth": _close(depth_per_frame, expected_depth_per_frame,
                            0.05 + 0.1 * expected_depth_per_frame),
            "mano": _close(mano_per_frame, expected_mano_per_frame,
                           0.05 + 0.1 * expected_mano_per_frame),
        },
        "two_hand_frames": wc_get("two_hand_complete"),
        "single_hand_frames": wc_get("single_hand_complete"),
    }
    integration_complete = bool(
        args.stage == "full" and three_models
        and all(integrity[k] for k in ("yolo_runs", "depth_runs", "mano_runs", "cpu_chain_runs"))
        and all(integrity["call_ratio_ok"].values())
        and wc_get("complete_pairs") > 0)
    # 评审要求：measurement_complete 还必须覆盖"reader 已 join、引擎未故障、pending 归零"
    lifecycle_ok = bool(not gate.fault and gate.snapshot()["active_frames"] == 0
                        and all(reader_join) and not any(v for v in engine_faulted.values() if v)
                        and all(v == 0 for v in pending.values() if v is not None))
    measurement_complete = bool(resmon.samples >= 3 and dur_s >= 10.0
                                and time.monotonic_ns() >= measure_t1 and wc_get("emitted_in_window") > 0
                                and events.dropped == 0 and lifecycle_ok
                                and not any(counters.get(k, 0) for k in
                                            ("finish_exception", "producer_exception", "reader_exceptions",
                                             "yolo_fail", "hand_fail", "injected_abandon_depth")))
    # 负载校验的分母是**计划手任务**（hand_tasks），不是成功结果：
    # 否则失败的手会同时从分子分母消失，把覆盖率算虚高。
    planned = max(1, wc_get("hand_tasks"))
    cpu_workload_validated = bool(
        wc_get("hand_results") > 0
        and wc_get("mano_forward_count") >= 2 * wc_get("hand_results")
        and wc_get("solver_executed") >= 0.99 * planned
        and wc_get("collision_proxy_built") >= wc_get("hand_results")
        and wc_get("filter_updates") >= wc_get("hand_results")
        and wc_get("hand_results") >= 0.99 * planned)
    performance_target_met = bool(
        wc_get("two_hand_complete") / dur_s >= 29.7
        and lat.size and float(np.percentile(lat, 95)) <= 100.0
        and cpu_workload_validated)

    # 方案 §8.2：窗口 FPS 只用"在 t1 之前完成"的帧；排空完成单独统计
    complete_before_t1 = wc_get("complete_before_t1")
    complete_during_drain = wc_get("complete_during_drain")
    summary["fps"]["complete_pairs_fps_window"] = complete_before_t1 / dur_s
    summary["fps"]["complete_pairs_fps_window_definition"] = "在 measure_t1 之前完成的帧 / 窗口时长"
    summary["fps"]["hands_frame_fraction"] = (
        wc_get("frames_with_hands") / max(1, wc_get("admitted_pairs")))
    summary["fps"]["hand_depth_sample_hz"] = wc_get("depth_samples") / dur_s
    summary["drain"] = {
        "drain_seconds": float(max(0.0, (time.monotonic_ns() - (win["t1"] or measure_t1)) / 1e9)),
        "admitted_in_window": int(wc_get("admitted_pairs")),
        "completed_before_t1": int(complete_before_t1),
        "completed_during_drain": int(complete_during_drain),
        "unfinished_or_failed": int(max(0, wc_get("admitted_pairs") - complete_before_t1
                                        - complete_during_drain)),
        "failed_hands": int(wc_get("hand_fail")),
        "note": "窗口 FPS 与排空完成分开统计（方案 §8.2）",
    }

    # 令牌三态账：submitted = waited + drained + abandoned + pending
    _sub = sum(int(e.submitted) for e in (yolo_engine, depth_engine, mano_engine) if e is not None)
    _wai = int(counters.get("tokens_waited", 0))
    _drn = int(counters.get("tokens_drained", 0))
    _abn = int(counters.get("tokens_abandoned", 0))
    _pend = sum(int(v) for v in (pending.values() if isinstance(pending, dict) else [])
                if isinstance(v, (int, float)))
    summary["token_accounting"] = {
        "submitted": _sub,
        "waited": _wai,
        "drained_after_exception": _drn,
        "abandoned_by_injection": _abn,
        "pending_at_exit": _pend,
        "balanced": bool(_sub == _wai + _drn + _pend),
        "note": "submitted = waited + drained + pending; abandoned is a subset of pending",
    }

    # 批次闭合：同一批帧（admit 落在测量窗口内）的 释放 / 丢弃 / 准入 / 完成 必须对得上
    releases_win = wc_get("releases_in_window")
    dropped_win = wc_get("slot_dropped_in_window")
    if "source_cohort" in replay_stats:
        releases_win = replay_stats["source_cohort"]["released"]
        dropped_win = replay_stats["source_cohort"]["dropped"]
    admitted_win = wc_get("admitted_pairs")
    emitted_win = wc_get("emitted_in_window")
    summary["closure"] = {
        "releases_in_window": int(releases_win),
        "slot_dropped_in_window": int(dropped_win),
        "admitted_in_window": int(admitted_win),
        "emitted_in_window": int(emitted_win),
        "completed_pairs_in_window": int(wc_get("complete_pairs")),
        "hand_tasks_in_window": int(wc_get("hand_tasks")),
        "hand_results_in_window": int(wc_get("hand_results")),
        "balanced_release_to_admit": (replay_stats.get("source_cohort", {}).get("balanced")
            and replay_stats["source_cohort"]["consumed"] ==
                replay_stats["source_cohort"]["admitted"] + replay_stats["source_cohort"]["rejected"])
            if "source_cohort" in replay_stats else None,
        "balanced_admit_to_emit": bool(admitted_win == emitted_win),
        "hand_success_fraction": (wc_get("hand_results") / max(1, wc_get("hand_tasks"))),
        "source_cohort": replay_stats.get("source_cohort"),
        "note": "admission cohort includes drain; release closure uses separate scheduled-release cohort with pending/rejected boundary frames",
    }

    hand_results = max(1, wc_get("hand_results"))
    summary["coverage"] = {
        "hands_per_frame": hands_per_frame,
        "planned_hand_tasks": int(wc_get("hand_tasks")),
        "successful_hand_results": int(wc_get("hand_results")),
        "failed_hand_tasks": int(wc_get("hand_fail")),
        "hand_success_fraction": wc_get("hand_results") / planned,
        # 分母一律用计划任务数
        "depth_sampled_fraction": wc_get("depth_samples") / planned,
        "valid_depth_fraction": wc_get("depth_numeric_valid") / planned,
        "geometry_fallback_fraction": wc_get("geometry_fallback") / planned,
        "solver_executed_fraction": wc_get("solver_executed") / planned,
        "solver_skipped_fraction": wc_get("solver_skipped") / planned,
        "geometry_mode": geo.GEOMETRY_MODE,
        "stereo_geometry_valid": False,
        "metric_valid": False,
        "solver_impl": args.solver_impl,
    }

    summary["conclusions"] = {
        "integration_complete": integration_complete,
        "measurement_complete": measurement_complete,
        "cpu_workload_validated": cpu_workload_validated,
        "performance_target_met": performance_target_met,
        "accuracy_validated": False,
        "integrity": integrity,
        "notes": {
            "frame_window_implemented": args.window,
            "frame_window_requested": args.frame_window,
            "scheduler": "strict admission; single producer and bounded finisher",
        },
    }
    summary["admission"] = gate.snapshot()
    summary["cpu_budget"] = summarize_cpu(resmon.cpu_samples, win["t0"], win["t1"],
                                           wc_get("two_hand_before_t1"))
    summary["fps"]["two_hand_fps_window"] = wc_get("two_hand_before_t1") / dur_s
    summary["cpu_budget"]["denominator"] = "cohort two-hand frames emitted before t1; window CPU includes all application work"
    summary["latency_ms"]["p99"] = float(np.percentile(lat, 99)) if lat.size else None
    summary["source_age_ms"]["p99"] = float(np.percentile(src, 99)) if src.size else None
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    say("[fps]", json.dumps(summary["fps"], indent=1))
    say("[latency]", json.dumps(summary["latency_ms"]))
    say("[conclusions]", json.dumps(summary["conclusions"]["integrity"], indent=1),
        json.dumps({k: v for k, v in summary["conclusions"].items() if isinstance(v, bool)}, indent=1))
    say("[out]", str(out_dir))
    for eng in (yolo_engine, depth_engine, mano_engine):
        if eng is not None:
            try:
                eng.close()
            except Exception:  # noqa: BLE001
                pass
    log.close()
    if not all(reader_join) or any(v for v in engine_faulted.values() if v):
        os._exit(2)  # isolated run: avoid destructing quarantined device/camera owners
    if gate.fault:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
