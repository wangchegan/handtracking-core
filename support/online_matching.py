#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""在线手部匹配: 跨目配对(A) + 跨帧关联(B)。纯 numpy + scipy, 无 torch。

两个彼此独立的分配问题, 都用匈牙利算法 (scipy.optimize.linear_sum_assignment):
  (A) 同帧跨目配对 : 左目哪个框 <-> 右目哪个框   （极线先验 + 手性 + 尺寸）
  (B) 同目跨帧关联 : 本帧的框 <-> 已有轨迹      （Kalman 预测 + 手性 + 尺寸）

数据驱动先验: 现在没做双目校正, 极线不是水平线(实测同手 yL-yR 中位 64.8px),
所以用「两目各只有 1 个框」的无歧义帧来拟合 dy 与 视差/框宽 的分布,
再以负对数似然作为代价, 而不是用固定阈值。

离线开发/可视化见 yolo_test/dev_matching.py
"""
import itertools
import json
import math
import time

import numpy as np
from scipy.optimize import linear_sum_assignment

INF = 1e6
SMALL_N = 4          # <= 这个规模用穷举(避开 scipy 的固定调用开销)


def assign(C):
    """最小代价二部匹配。返回 (rows, cols)。

    小规模(T,O <= SMALL_N)用全排列穷举: 上界 4! = 24 种, 纯 Python 只要几微秒。
    大规模才退回 scipy.linear_sum_assignment —— 它对**极小矩阵**也有约 150us 的
    固定开销, 而跟踪场景里 T/O 几乎永远 <= 4, 所以短路能省掉绝大部分时间。
    """
    T, O = C.shape
    if T == 0 or O == 0:
        return [], []
    if max(T, O) <= SMALL_N:
        best, pair = None, []
        if T <= O:
            for combo in itertools.permutations(range(O), T):
                v = 0.0
                for i, j in enumerate(combo):
                    v += C[i, j]
                    if best is not None and v >= best:
                        break
                else:
                    if best is None or v < best:
                        best, pair = v, [(i, combo[i]) for i in range(T)]
        else:
            for combo in itertools.permutations(range(T), O):
                v = 0.0
                for j, i in enumerate(combo):
                    v += C[i, j]
                    if best is not None and v >= best:
                        break
                else:
                    if best is None or v < best:
                        best, pair = v, [(combo[j], j) for j in range(O)]
        if pair:
            return [p[0] for p in pair], [p[1] for p in pair]
        return [], []
    return linear_sum_assignment(C)

DEFAULTS = dict(
    # 生命周期
    conf=0.25,             # 低于此分数的新检测不建新轨迹
    max_age=15,            # 连续多少帧没配上就删除轨迹
    max_fill=5,            # 单目连续补齐的最大帧数
    cls_decay=0.95,        # 手性投票的泄漏系数(越小越"记不住")
    cls_margin=1.5,        # 投票越过这个边界才允许翻转手性
    ab_alpha=0.5,          # alpha-beta 位置增益
    ab_beta=0.25,          # alpha-beta 速度增益
    min_hits=2,            # 至少被观测到几次才允许输出(抑制噪声单帧)
    # (A) 跨目配对 代价权重
    w_epi=1.0, w_hand_pair=2.0, w_size_pair=0.5,
    dy_slack=8.0,          # 允许超出先验 [p01,p99] 的像素余量
    w_ratio_pair=(0.5, 2.0),   # 左右目框宽之比的门限
    # (B) 跨帧关联 代价权重
    w_pos=1.0, w_size=0.3, w_hand_track=2.0,
    gate_min=40.0,         # 关联门限下限(px)
    gate_k=1.2,            # 关联门限 = gate_k * 上一帧框对角线
    size_gate=0.7,         # |dw|/w 超过该值即认为不可能是同一目标
    # Kalman (单位: 像素 / 像素每帧)
    q_pos=1.0, q_size=0.5, q_vel=0.3, r_obs=9.0, r_size=25.0,
)


# ----------------------------------------------------------------- 工具
def box_center(b):
    return ((b[0] + b[2]) * 0.5, (b[1] + b[3]) * 0.5)


def box_wh(b):
    return (b[2] - b[0], b[3] - b[1])


def box_diag(b):
    w, h = box_wh(b)
    return math.hypot(w, h)


def _norm(boxes):
    """统一成 [(x1,y1,x2,y2,score,cls), ...] 的 list"""
    out = []
    for b in boxes or ():
        if len(b) >= 6:
            out.append((float(b[0]), float(b[1]), float(b[2]), float(b[3]),
                        float(b[4]), int(b[5])))
        else:
            out.append((float(b[0]), float(b[1]), float(b[2]), float(b[3]),
                        float(b[4]) if len(b) > 4 else 1.0, 0))
    return out


def _kp_at(kps, i):
    """取第 i 个检测的关键点。补齐(预测)帧没有关键点 -> None。"""
    if kps is None or i is None or i >= len(kps):
        return None
    return kps[i]


# ----------------------------------------------------------------- 单眼 Kalman
class Track2D:
    """单眼 2D 常速度滤波 (alpha-beta)。**纯 Python, 不用 numpy。**

    为什么不用卡尔曼: 匹配只需要"准的位置预测", 不需要协方差矩阵。
    实测背景——用 numpy 卡尔曼时, 2.11 条轨迹/帧却要 0.34ms(预测)+0.9ms(其余),
    因为瓶颈是 numpy 对**极小矩阵**的固定调用开销(单次 10~30us), 不是计算量。
    换成 8 个 float + 两次乘加后, 同等工作量降到微秒级。

    state: cx, cy, w, h, vx, vy, vw, vh (像素 / 每帧位移)
    """

    __slots__ = ("cx", "cy", "w", "h", "vx", "vy", "vw", "vh",
                 "a", "b", "last_score", "_p")

    def __init__(self, box, score=1.0, cfg=None):
        c = cfg or {}
        cx, cy = box_center(box)
        w, h = box_wh(box)
        self.cx, self.cy = cx, cy
        self.w, self.h = max(w, 2.0), max(h, 2.0)
        self.vx = self.vy = self.vw = self.vh = 0.0
        self.a = float(c.get("ab_alpha", 0.5))
        self.b = float(c.get("ab_beta", 0.25))
        self.last_score = float(score)
        self._p = (cx, cy, self.w, self.h)

    def box(self):
        cx, cy, w, h = self._p
        return (cx - w * 0.5, cy - h * 0.5, cx + w * 0.5, cy + h * 0.5)

    def predict(self):
        self._p = (self.cx + self.vx, self.cy + self.vy,
                   max(2.0, self.w + self.vw), max(2.0, self.h + self.vh))
        return self.box()

    def update(self, box, score=1.0):
        cx, cy = box_center(box)
        w, h = box_wh(box)
        px, py, pw, ph = self._p
        rx, ry, rw, rh = cx - px, cy - py, w - pw, h - ph
        sg = max(0.2, float(score))          # 分数低 -> 少信观测
        a, b = self.a * sg, self.b * sg
        self.cx, self.cy = px + a * rx, py + a * ry
        self.w, self.h = pw + a * rw, ph + a * rh
        self.vx += b * rx
        self.vy += b * ry
        self.vw += b * rw
        self.vh += b * rh
        self.last_score = float(score)
        self._p = (self.cx, self.cy, self.w, self.h)
        return self.box()


# ----------------------------------------------------------------- 极线先验
class EpipolarPrior:
    """dy = yL - yR 与 disp/w 的数据驱动分布(中位数 + 稳健尺度)。

    用无歧义帧(两目各只有 1 个框)拟合 —— 那时配对是确定的。
    """

    def __init__(self, dy_med=60.0, dy_scale=12.0, dy_lo=-1e9, dy_hi=1e9,
                 ratio_med=0.16, ratio_scale=0.08):
        self.dy_med = float(dy_med)
        self.dy_scale = max(1e-3, float(dy_scale))
        self.dy_lo, self.dy_hi = float(dy_lo), float(dy_hi)
        self.ratio_med = float(ratio_med)
        self.ratio_scale = max(1e-3, float(ratio_scale))

    @classmethod
    def fit(cls, rows, min_samples=50):
        dy, ratio = [], []
        for r in rows:
            L = r.get("detL", {}).get("boxes") or []
            R = r.get("detR", {}).get("boxes") or []
            if len(L) == 1 and len(R) == 1:
                yl, yr = box_center(L[0])[1], box_center(R[0])[1]
                xl, xr = box_center(L[0])[0], box_center(R[0])[0]
                w = max(1.0, box_wh(L[0])[0])
                dy.append(yl - yr)
                ratio.append((xl - xr) / w)
        p = cls()
        if len(dy) >= min_samples:
            dy = np.asarray(dy)
            med = float(np.median(dy))
            # 稳健尺度: 1.4826 * MAD
            mad = float(np.median(np.abs(dy - med)))
            p.dy_med = med
            p.dy_scale = max(3.0, 1.4826 * mad)
            p.dy_lo = float(np.percentile(dy, 1))
            p.dy_hi = float(np.percentile(dy, 99))
            if ratio:
                rt = np.asarray(ratio)
                rm = float(np.median(rt))
                p.ratio_med = rm
                p.ratio_scale = max(0.02, 1.4826 * float(np.median(np.abs(rt - rm))))
        p.n_samples = len(dy)
        return p

    def nll(self, dy):
        """(yL - yR) 偏离同手分布的负对数似然 —— 越小越像同一只手"""
        z = abs(float(dy) - self.dy_med) / self.dy_scale
        return 0.5 * z * z                     # 高斯的负对数似然(去掉常数)

    def ok(self, dy, slack=8.0):
        """硬门限: 落在 [p01,p99] 之外太多就直接否决"""
        return (self.dy_lo - slack) <= dy <= (self.dy_hi + slack)

    def to_json(self):
        return dict(dy_med=self.dy_med, dy_scale=self.dy_scale,
                    dy_lo=self.dy_lo, dy_hi=self.dy_hi,
                    ratio_med=self.ratio_med, ratio_scale=self.ratio_scale)

    @classmethod
    def from_json(cls, d):
        return cls(**{k: v for k, v in d.items() if k in
                      ("dy_med", "dy_scale", "dy_lo", "dy_hi",
                       "ratio_med", "ratio_scale")})


# ----------------------------------------------------------------- 手部轨迹
class HandTrack:
    """一只手(跨两只眼)的轨迹状态"""

    def __init__(self, tid, is_right):
        self.tid = tid
        self.is_right = int(is_right)
        self.kf = {"L": None, "R": None}
        self.box = {"L": None, "R": None}       # 本帧最终使用的框
        self.obs = {"L": None, "R": None}       # 本帧真正观测到的框(非补齐)
        self.kp = {"L": None, "R": None}        # 本帧真正观测到的 21 关键点(检测域)，供手中心
        self.filled = {"L": False, "R": False}
        self.score = 0.0
        self.miss = 0
        self.hits = 0
        self.age = 0
        self.fill_run = {"L": 0, "R": 0}
        self.cls_vote = 0.0        # >0 偏右手, <0 偏左手 (按分数加权)
        self.cls_win = None        # 当前锁定的手性

    def alive(self):
        return self.miss <= 0

    def state(self):
        """对外输出的一条手部状态"""
        return dict(tid=self.tid, is_right=self.is_right, score=self.score,
                    boxL=self.box["L"], boxR=self.box["R"],
                    kpL=self.kp["L"], kpR=self.kp["R"],
                    observed={"L": self.obs["L"] is not None,
                              "R": self.obs["R"] is not None},
                    miss=self.miss, hits=self.hits, age=self.age)


# ----------------------------------------------------------------- 主匹配器
class HandTracker:
    def __init__(self, prior=None, cfg=None):
        self.cfg = dict(DEFAULTS)
        if cfg:
            self.cfg.update(cfg)
        self.prior = prior or EpipolarPrior()
        self.tracks = []
        self.frame = 0
        self._next_tid = 1
        self.stats = dict(id_switch=0, new_track=0, fill=0, frames=0, t_ms=0.0,
                          t_predict=0.0, t_pair=0.0, t_assoc=0.0, t_rest=0.0,
                          max_tracks=0, sum_tracks=0, max_dets=0)

    # ---------------- (A) 跨目配对 ----------------
    def _pair_eyes(self, L, R):
        c = self.cfg
        nL, nR = len(L), len(R)
        if nL == 0 or nR == 0:
            return [], list(range(nL)), list(range(nR))
        if nL == 1 and nR == 1:            # 免掉一次 LSA 调用
            dy = box_center(L[0])[1] - box_center(R[0])[1]
            wa, wb = max(1.0, box_wh(L[0])[0]), max(1.0, box_wh(R[0])[0])
            lo, hi = self.cfg["w_ratio_pair"]
            if self.prior.ok(dy, self.cfg["dy_slack"]) and lo <= wa / wb <= hi:
                return [(0, 0)], [], []
            return [], [0], [0]
        C = np.full((nL, nR), INF)
        for i, a in enumerate(L):
            for j, b in enumerate(R):
                dy = box_center(a)[1] - box_center(b)[1]
                if not self.prior.ok(dy, c["dy_slack"]):
                    continue
                wa, wb = max(1.0, box_wh(a)[0]), max(1.0, box_wh(b)[0])
                rt = wa / wb
                lo, hi = c["w_ratio_pair"]
                if not (lo <= rt <= hi):
                    continue
                cost = (c["w_epi"] * self.prior.nll(dy)
                        + c["w_hand_pair"] * (1.0 if a[5] != b[5] else 0.0)
                        + c["w_size_pair"] * abs(rt - 1.0))
                C[i, j] = cost
        rows, cols = assign(C)
        pairs, usedL, usedR = [], set(), set()
        for i, j in zip(rows, cols):
            if C[i, j] >= INF:
                continue
            pairs.append((int(i), int(j)))
            usedL.add(int(i)); usedR.add(int(j))
        return pairs, [i for i in range(nL) if i not in usedL], \
                     [j for j in range(nR) if j not in usedR]

    # ---------------- (B) 跨帧关联 ----------------
    def _associate(self, obs, pred):
        """obs: [{L,R}] ; pred: {tid: {L: box, R: box}}"""
        c = self.cfg
        T, O = len(self.tracks), len(obs)
        if T == 0 or O == 0:
            return [], set(), set()
        C = np.full((T, O), INF)
        for k, tr in enumerate(self.tracks):
            # 注意: update() 已经把 tr.box 清空, 这里必须用**预测框**做参考
            pv = pred.get(tr.tid) or {}
            ref = pv.get("L")
            if ref is None:
                ref = pv.get("R")
            if ref is None:
                continue
            gate = max(c["gate_min"], c["gate_k"] * box_diag(ref))
            for o, ob in enumerate(obs):
                d, n = 0.0, 0
                bad = False
                for e in ("L", "R"):
                    det = ob[e]
                    if det is None:
                        continue
                    pb = pred[tr.tid][e]
                    if pb is None:
                        continue
                    dd = math.hypot(box_center(det)[0] - box_center(pb)[0],
                                    box_center(det)[1] - box_center(pb)[1])
                    if dd > gate:
                        bad = True; break
                    d += dd / gate
                    n += 1
                if bad or n == 0:
                    continue
                # 尺寸变化
                dw = max(abs(box_wh(ob[e])[0] - box_wh(ref)[0]) / max(1.0, box_wh(ref)[0])
                         for e in ("L", "R") if ob[e] is not None)
                if dw > c["size_gate"]:
                    continue
                cls = ob["is_right"]
                cost = (c["w_pos"] * (d / n) + c["w_size"] * dw
                        + c["w_hand_track"] * (1.0 if cls != tr.is_right else 0.0))
                C[k, o] = cost
        rows, cols = assign(C)
        pairs, usedT, usedO = [], set(), set()
        for k, o in zip(rows, cols):
            if C[k, o] >= INF:
                continue
            pairs.append((int(k), int(o)))
            usedT.add(int(k)); usedO.add(int(o))
        return pairs, usedT, usedO

    # ---------------- 主入口 ----------------
    def update(self, detsL, detsR, kpL=None, kpR=None):
        c = self.cfg
        self.frame += 1
        self.stats["frames"] += 1
        L, R = _norm(detsL), _norm(detsR)
        kps = {"L": kpL, "R": kpR}      # 与 L/R 同序的关键点(可为 None)，仅用于手中心

        # 1) 所有轨迹在本帧各眼预测一拍
        _t0 = time.perf_counter()
        pred = {}
        for tr in self.tracks:
            pred[tr.tid] = {}
            for e in ("L", "R"):
                kf = tr.kf[e]
                pred[tr.tid][e] = kf.predict() if kf is not None else None
                tr.box[e] = None; tr.filled[e] = False; tr.obs[e] = None
                tr.kp[e] = None
        _t1 = time.perf_counter()

        # 2) (A) 跨目配对 -> 本帧"手观测"
        pairs, freeL, freeR = self._pair_eyes(L, R)
        _t2 = time.perf_counter()
        obs = []
        for i, j in pairs:
            cls = L[i][5] if L[i][4] >= R[j][4] else R[j][5]
            obs.append({"L": L[i], "R": R[j], "is_right": cls, "pair": True,
                        "iL": i, "iR": j})
        for i in freeL:
            obs.append({"L": L[i], "R": None, "is_right": L[i][5], "pair": False,
                        "iL": i, "iR": None})
        for j in freeR:
            obs.append({"L": None, "R": R[j], "is_right": R[j][5], "pair": False,
                        "iL": None, "iR": j})

        # 3) (B) 跨帧关联
        apairs, usedT, usedO = self._associate(obs, pred)
        _t3 = time.perf_counter()
        for k, o in apairs:
            tr, ob = self.tracks[k], obs[o]
            for e in ("L", "R"):
                if ob[e] is None:
                    continue
                if tr.kf[e] is None:
                    tr.kf[e] = Track2D(ob[e], ob[e][4], c)
                    tr.kf[e].predict()
                tr.kf[e].update(ob[e], ob[e][4])
                tr.box[e] = ob[e]
                tr.obs[e] = ob[e]
                tr.kp[e] = _kp_at(kps[e], ob["i" + e])
                tr.fill_run[e] = 0
            tr.score = max(x[4] for x in (ob["L"], ob["R"]) if x is not None)
            # 手性: 按分数加权的泄漏积分 + 迟滞, 抑制模型 cls 的单帧抖动
            tr.cls_vote = tr.cls_vote * c["cls_decay"] + \
                (1.0 if ob["is_right"] else -1.0) * max(0.1, tr.score)
            if tr.cls_win is None:
                tr.cls_win = int(ob["is_right"])
            elif tr.cls_vote > c["cls_margin"] and tr.cls_win == 0:
                tr.cls_win = 1
            elif tr.cls_vote < -c["cls_margin"] and tr.cls_win == 1:
                tr.cls_win = 0
            tr.is_right = tr.cls_win
            tr.hits += 1
            tr.age += 1
            tr.miss = 0
            # 单目补齐: 另一只眼没有观测 -> 用 Kalman 预测补(限 max_fill 帧)
            for e in ("L", "R"):
                if tr.box[e] is None and tr.kf[e] is not None:
                    if tr.fill_run[e] < c["max_fill"]:
                        pb = (pred.get(tr.tid) or {}).get(e)
                        tr.box[e] = pb if pb is not None else tr.kf[e].box()
                        tr.filled[e] = True
                        tr.fill_run[e] += 1
                        self.stats["fill"] += 1

        # 4) 未匹配的观测 -> 新建轨迹
        n_old = len(self.tracks)      # 本帧之前就存在的轨迹数
        for o in range(len(obs)):
            if o in usedO:
                continue
            ob = obs[o]
            if ob["L"] is not None and ob["L"][4] < c["conf"]:
                continue
            if ob["R"] is not None and ob["L"] is None and ob["R"][4] < c["conf"]:
                continue
            tr = HandTrack(self._next_tid, ob["is_right"])
            self._next_tid += 1
            for e in ("L", "R"):
                if ob[e] is None:
                    continue
                tr.kf[e] = Track2D(ob[e], ob[e][4], c)
                tr.kf[e].predict()
                tr.box[e] = ob[e]
                tr.obs[e] = ob[e]
                tr.kp[e] = _kp_at(kps[e], ob["i" + e])
            tr.score = max(x[4] for x in (ob["L"], ob["R"]) if x is not None)
            tr.hits = 1
            self.tracks.append(tr)
            self.stats["new_track"] += 1

        # 5) 未匹配的轨迹: 记 miss, 继续用预测外推
        for k, tr in enumerate(self.tracks):
            if k >= n_old:          # 本帧刚新建的, 不该算 miss
                continue
            if k in usedT:
                continue
            tr.miss += 1
            tr.age += 1
            for e in ("L", "R"):
                if tr.kf[e] is None:
                    continue
                if tr.fill_run[e] < c["max_fill"]:
                    pb = (pred.get(tr.tid) or {}).get(e)
                    tr.box[e] = pb if pb is not None else tr.kf[e].box()
                    tr.filled[e] = True
                    tr.fill_run[e] += 1

        # 6) 回收
        self.tracks = [t for t in self.tracks if t.miss <= c["max_age"]]

        # 7) 输出(只输出"观测到过至少 min_hits 次"的轨迹)
        _t4 = time.perf_counter()
        st = self.stats
        st["t_predict"] += (_t1 - _t0) * 1e3
        st["t_pair"] += (_t2 - _t1) * 1e3
        st["t_assoc"] += (_t3 - _t2) * 1e3
        st["t_rest"] += (_t4 - _t3) * 1e3
        st["max_tracks"] = max(st["max_tracks"], len(self.tracks))
        st["sum_tracks"] += len(self.tracks)
        st["max_dets"] = max(st["max_dets"], len(L) + len(R))
        return [t.state() for t in self.tracks
                if t.hits >= c["min_hits"] or t.miss == 0]


def load_prior(path):
    with open(path) as f:
        return EpipolarPrior.from_json(json.load(f))
