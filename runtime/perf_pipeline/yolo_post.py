"""YOLO head-split 输出解码：DFL 与 NMS。纯 NumPy，无厂商依赖。

对应板端 ``detector_headsplit320_nv12.bin``（320 输入，2100 anchor）与
640 输入版本（8400 anchor）的 CPU 后处理：

    box_dist  (4, 16, N)   4 条边 × 16 个 bin
    cls       (2, N)       左右手两类
    kpts      (21, 3, N)   21 个关键点 × (x, y, score)

抽出成独立模块的原因：整图 softmax 的成本与 anchor 数成正比，而真正需要解码的
只是置信度过阈值的少数候选。板端 640 输入版实测后处理约 37.8 ms（8400 个 anchor
全部做 softmax，约 53.7 万次指数运算）；改为只算候选（通常约 20 个）后降到
0.5~1.4 ms。**绝对耗时会随平台变化**，可复现的是算法本身与两者的倍差。

用法::

    from runtime.perf_pipeline.yolo_post import decode
    out = decode(box_dist, cls, kpts, anchor, stride, conf_thr=0.25)
    out["boxes"], out["scores"], out["clsids"], out["kps"], out["stats"]

微基准（任意机器，不需要板卡与模型）::

    python -m runtime.perf_pipeline.yolo_post
"""

from __future__ import annotations

import time

import numpy as np

BINS = np.arange(16, dtype=np.float32)


def dfl(d: np.ndarray) -> np.ndarray:
    """Distribution Focal Loss 解码：(4, 16, K) -> (4, K)，单位是 grid。

    对每个 bin 分布做 softmax 后取 bin 下标的加权和。数值上用减最大值避免溢出。
    调用方应只传入候选 anchor，不要传整图。
    """
    d = np.asarray(d, dtype=np.float32)
    if d.ndim != 3 or d.shape[1] != BINS.size:
        raise ValueError(f"dfl expects (4, 16, K), got {d.shape}")
    m = d.max(axis=1, keepdims=True)
    e = np.exp(d - m)
    p = e / e.sum(axis=1, keepdims=True)
    return (p * BINS[None, :, None]).sum(axis=1)


def dist2bbox(ltrb: np.ndarray, anchor: np.ndarray, stride: np.ndarray) -> np.ndarray:
    """(4, K) 的 ltrb(grid) + anchor + stride -> (4, K) 的 xywh(pixel)。"""
    ltrb = np.asarray(ltrb, dtype=np.float32)
    anchor = np.asarray(anchor, dtype=np.float32)
    stride = np.asarray(stride, dtype=np.float32).reshape(1, -1)
    lt, rb = ltrb[:2], ltrb[2:4]
    x1y1 = anchor - lt
    x2y2 = anchor + rb
    cxy = (x1y1 + x2y2) * 0.5
    wh = x2y2 - x1y1
    return np.concatenate([cxy, wh], axis=0) * stride


def nms_np(boxes: np.ndarray, scores: np.ndarray, iou_thr: float) -> np.ndarray:
    """向量化贪心 NMS，返回保留下标。

    不用 ``cv2.dnn.NMSBoxes``：候选一多它会退化到 20 ms 以上且耗时随手的出现而抖动。
    这里每轮只在剩余集合上做一次向量化的 IoU 计算。
    """
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    scores = np.asarray(scores, dtype=np.float32).reshape(-1)
    if boxes.shape[0] == 0:
        return np.zeros((0,), np.int64)
    if boxes.shape[0] != scores.shape[0]:
        raise ValueError("boxes and scores must have the same length")

    order = scores.argsort()[::-1]
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    keep: list[int] = []
    while order.size:
        i = order[0]
        keep.append(int(i))
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        iou = inter / (areas[i] + areas[rest] - inter + 1e-9)
        order = rest[iou <= iou_thr]
    return np.asarray(keep, dtype=np.int64)


def decode(
    box_dist: np.ndarray,
    cls: np.ndarray,
    kp3: np.ndarray,
    anchor: np.ndarray,
    stride: np.ndarray,
    conf_thr: float = 0.25,
    iou_thr: float = 0.45,
    max_cand: int = 300,
) -> dict:
    """head-split 输出 -> 检测结果。

    参数
    ----
    box_dist : (4, 16, N)
    cls      : (2, N)
    kp3      : (21, 3, N)
    anchor   : (2, N)  anchors.npz 的 anchor，单位 grid
    stride   : (N,)    每个 anchor 的 stride（8/16/32）
    conf_thr : 候选阈值，只有超过它的 anchor 才做 DFL
    max_cand : 候选上限，超出时按分数取前 max_cand 个
    iou_thr  : NMS 的 IoU 阈值

    返回
    ----
    dict，键为 ``boxes``(K,4 xyxy)、``scores``(K,)、``clsids``(K,)、
    ``kps``(K,21,3) 与 ``stats``。
    ``stats`` 里的 ``smax``/``smax_xy`` 是"全图最高分及其位置"，用于事后区分
    「被阈值挡住」「模型没看到」「分数高但在别处」三种情况。
    """
    box_dist = np.asarray(box_dist, dtype=np.float32)
    cls = np.asarray(cls, dtype=np.float32)
    kp3 = np.asarray(kp3, dtype=np.float32)
    anchor = np.asarray(anchor, dtype=np.float32)
    stride = np.asarray(stride, dtype=np.float32).reshape(-1)

    n = anchor.shape[1] if anchor.ndim == 2 else -1
    if n <= 0:
        raise ValueError(f"anchor expects (2, N), got {anchor.shape}")
    if box_dist.shape != (4, BINS.size, n):
        raise ValueError(f"box_dist expects (4, 16, {n}), got {box_dist.shape}")
    if cls.ndim != 2 or cls.shape[1] != n:
        raise ValueError(f"cls expects (C, {n}), got {cls.shape}")
    if kp3.ndim != 3 or kp3.shape[2] != n:
        raise ValueError(f"kp3 expects (21, 3, {n}), got {kp3.shape}")
    if stride.size != n:
        raise ValueError(f"stride expects ({n},), got {stride.shape}")

    scores_all = cls.max(axis=0)
    stats = {"total_anchors": int(n), "cand": 0, "kept": 0, "smax": 0.0, "smax_xy": None}
    if scores_all.size:
        si = int(np.argmax(scores_all))
        stats["smax"] = float(scores_all[si])
        stats["smax_xy"] = (
            float(anchor[0, si] * stride[si]),
            float(anchor[1, si] * stride[si]),
        )

    cand = np.nonzero(scores_all > conf_thr)[0]
    if cand.size == 0:
        return {
            "boxes": np.zeros((0, 4), np.float32),
            "scores": np.zeros((0,), np.float32),
            "clsids": np.zeros((0,), np.int64),
            "kps": np.zeros((0, kp3.shape[0], kp3.shape[1]), np.float32),
            "stats": stats,
        }
    if cand.size > max_cand:
        top = np.argpartition(scores_all[cand], -max_cand)[-max_cand:]
        cand = cand[top]

    ltrb = dfl(box_dist[:, :, cand])                       # (4, K)
    cx, cy, w, h = dist2bbox(ltrb, anchor[:, cand], stride[cand])
    boxes = np.stack(
        [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1
    ).astype(np.float32)
    scores = scores_all[cand].astype(np.float32)
    clsids = cls[:, cand].argmax(axis=0).astype(np.int64)
    kps = kp3[:, :, cand].transpose(2, 0, 1)               # (K, 21, 3)

    idx = nms_np(boxes, scores, iou_thr)
    stats["cand"] = int(cand.size)
    stats["kept"] = int(len(idx))
    return {
        "boxes": boxes[idx],
        "scores": scores[idx],
        "clsids": clsids[idx],
        "kps": kps[idx],
        "stats": stats,
    }


def full_anchor_dfl(box_dist: np.ndarray) -> np.ndarray:
    """朴素实现：对全部 anchor 做 DFL。仅用于对照，说明成本与 anchor 数成正比。"""
    return dfl(box_dist)


def _bench(n: int, hot: int, repeat: int) -> tuple[float, float]:
    rng = np.random.default_rng(0)
    box_dist = rng.normal(size=(4, 16, n)).astype(np.float32)
    cls = np.full((2, n), 0.01, np.float32)
    if hot:
        cls[0, rng.choice(n, size=min(hot, n), replace=False)] = 0.9
    kp3 = rng.random((21, 3, n)).astype(np.float32)
    stride = np.full((n,), 8.0, np.float32)
    gx = (np.arange(n, dtype=np.float32) % 40)
    gy = (np.arange(n, dtype=np.float32) // 40)
    anchor = np.stack([gx, gy]).astype(np.float32)

    t0 = time.perf_counter()
    for _ in range(repeat):
        full_anchor_dfl(box_dist)
    t_full = (time.perf_counter() - t0) / repeat

    t0 = time.perf_counter()
    for _ in range(repeat):
        decode(box_dist, cls, kp3, anchor, stride, conf_thr=0.25)
    t_cand = (time.perf_counter() - t0) / repeat
    return t_full, t_cand


if __name__ == "__main__":
    print("anchor 数   全量 DFL(ms)   仅候选(ms)   倍差")
    for n, hot in ((2100, 20), (8400, 20), (8400, 200)):
        t_full, t_cand = _bench(n=n, hot=hot, repeat=20)
        print(f"{n:>8}   {t_full*1e3:>12.3f}   {t_cand*1e3:>10.3f}   {t_full/max(t_cand,1e-9):>6.1f}x")
    print("\n说明：绝对耗时随平台与 numpy 版本变化；可复现的是两种做法在同一台机器上的倍差。")
