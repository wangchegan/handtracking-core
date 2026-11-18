#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CPU geometry chain for the performance prototype.

Everything here is deliberately explicit about being a *performance* stand-in
(``geometry_mode = uncalibrated_perf``, ``metric_valid = false``):

  * a fake pinhole camera (fx=fy=600, cx=479.5, cy=269.5, baseline 0.06 m, no distortion)
  * depth-proxy initialisation from the stereo model's centre disparity
  * rigid-root Gauss-Newton: fixed pose/shape, 6 DoF (rotation + translation),
    Huber-weighted reprojection over both eyes, exactly 3 iterations
  * causal EMA smoothing (root translation / 23 angles alpha=0.5, shape alpha=0.05,
    root rotation slerp alpha=0.5)
  * collision *proxy* generation only (spheres + capsules); no collision detection
"""

import math

import numpy as np

GEOMETRY_MODE = "uncalibrated_perf"
REFERENCE_FRAME = "perf_left_camera"

DEFAULT_CAMERA = {
    "image_size": [960, 540],
    "fx": 600.0, "fy": 600.0, "cx": 479.5, "cy": 269.5,
    "distortion": 0.0,
    "baseline_m": 0.06,
    "left": {"R": np.eye(3).tolist(), "t": [0.0, 0.0, 0.0]},
    "right": {"R": np.eye(3).tolist(), "t": [-0.06, 0.0, 0.0]},
    "reference_frame": REFERENCE_FRAME,
    "geometry_mode": GEOMETRY_MODE,
    "metric_valid": False,
}

# performance stand-ins, not physical values
SPHERE_RADIUS_M = 0.008
COLLISION_DETECTION_EXECUTED = False

SKELETON_EDGES = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
]


def skew(v):
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]], np.float64)


def exp_so3(w):
    th = float(np.linalg.norm(w))
    if th < 1e-12:
        return np.eye(3) + skew(w)
    k = np.asarray(w, np.float64) / th
    K = skew(k)
    return np.eye(3) + math.sin(th) * K + (1.0 - math.cos(th)) * (K @ K)


def log_so3(R):
    c = (np.trace(R) - 1.0) * 0.5
    c = max(-1.0, min(1.0, c))
    th = math.acos(c)
    if th < 1e-8:
        return np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) * 0.5
    if abs(math.pi - th) < 1e-6:
        w = np.sqrt(np.maximum((np.diag(R) + 1.0) * 0.5, 0.0))
        if R[2, 1] < R[1, 2]:
            w[0] = -w[0]
        if R[0, 2] < R[2, 0]:
            w[1] = -w[1]
        if R[1, 0] < R[0, 1]:
            w[2] = -w[2]
        return w / (np.linalg.norm(w) + 1e-12) * th
    return (np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
            * (th / (2.0 * math.sin(th))))


def slerp(R0, R1, alpha):
    d = log_so3(R1 @ R0.T)
    return exp_so3(alpha * d) @ R0


class PerfCamera(object):
    def __init__(self, cfg):
        self.cfg = cfg
        self.fx = float(cfg["fx"])
        self.fy = float(cfg["fy"])
        self.cx = float(cfg["cx"])
        self.cy = float(cfg["cy"])
        self.baseline = float(cfg["baseline_m"])
        self.R = {"L": np.asarray(cfg["left"]["R"], np.float64),
                  "R": np.asarray(cfg["right"]["R"], np.float64)}
        self.t = {"L": np.asarray(cfg["left"]["t"], np.float64),
                  "R": np.asarray(cfg["right"]["t"], np.float64)}
        self.metric_valid = bool(cfg.get("metric_valid", False))

    def project(self, eye, pts_cam):
        p = pts_cam @ self.R[eye].T + self.t[eye]
        z = p[:, 2]
        safe = np.where(np.abs(z) < 1e-6, 1e-6, z)
        u = self.fx * p[:, 0] / safe + self.cx
        v = self.fy * p[:, 1] / safe + self.cy
        return np.stack([u, v], axis=1), z

    def backproject(self, u, v, z):
        return np.array([(u - self.cx) / self.fx * z,
                         (v - self.cy) / self.fy * z, z], np.float64)


def disparity_to_z_proxy(disp_px, sx=1.0, x0_left=0, x0_right=0, camera=None,
                         lo=0.15, hi=2.0, fallback_z=0.5):
    """d_full = d_model/sx + x0_left - x0_right ; z = fx*b/d_full.

    Only a numerical connection for this perf configuration; NOT valid metrical
    depth on uncalibrated data.
    """
    # fallback_reason 用于把"回退"拆成可诊断的几类，而不是笼统算一个比例：
    #   no_disparity       采样邻域里没有有效（有限且>0）视差
    #   non_positive_d_full 换算到全图后的视差 <= 0（未校正时左右窗口偏移造成的典型情况）
    #   z_out_of_range     z 不在 [lo, hi]
    out = {"depth_proxy_used": False, "geometry_fallback": False,
           "proxy_transform_unsupported": False, "z_proxy_m": None,
           "fallback_reason": None, "d_full_px": None}
    if disp_px is None or not np.isfinite(disp_px):
        out["geometry_fallback"] = True
        out["fallback_reason"] = "no_disparity"
        out["z_proxy_m"] = fallback_z
        return out
    d_full = float(disp_px) / float(sx) + float(x0_left) - float(x0_right)
    out["d_full_px"] = d_full
    if d_full <= 0:
        out["geometry_fallback"] = True
        out["fallback_reason"] = "non_positive_d_full"
        out["z_proxy_m"] = fallback_z
        return out
    fx = camera.fx if camera is not None else 600.0
    bl = camera.baseline if camera is not None else 0.06
    z = fx * bl / d_full
    out["z_uncapped_m"] = float(z)
    if not np.isfinite(z) or z < lo or z > hi:
        out["geometry_fallback"] = True
        out["fallback_reason"] = "z_out_of_range"
        out["z_proxy_m"] = fallback_z
        return out
    out["depth_proxy_used"] = True
    out["z_proxy_m"] = float(z)
    return out


def huber_weight(r, delta):
    a = np.abs(r)
    return np.where(a <= delta, 1.0, delta / np.maximum(a, 1e-9))


def skew_batch(v):
    """(N,3) -> (N,3,3) 反对称矩阵批量版（向量化求解器用）。"""
    v = np.asarray(v, np.float64)
    O = np.zeros((v.shape[0], 3, 3), np.float64)
    O[:, 0, 1] = -v[:, 2]
    O[:, 0, 2] = v[:, 1]
    O[:, 1, 0] = v[:, 2]
    O[:, 1, 2] = -v[:, 0]
    O[:, 2, 0] = -v[:, 1]
    O[:, 2, 1] = v[:, 0]
    return O


def solve_rigid_root(camera, joints_local, obs_uv, obs_score, obs_valid,
                     R0=None, t0=None, iters=3, huber_px=5.0,
                     rot_scale=0.2, trans_scale=0.05, damping=1e-3,
                     max_trans_step=0.05, max_rot_step_deg=10.0):
    """Rigid-root optimisation (vectorised).

    与 :func:`_solve_rigid_root_ref`（逐点 Python 循环版）数学等价：固定局部 joints，
    只优化根 6 DoF；Huber(5 px) 按检测分数加权；恰好 ``iters`` 次 Gauss-Newton；
    变量按 0.2 rad / 0.05 m 归一化；阻尼 1e-3；单步上限 10° / 0.05 m。
    约定：``R_new = Exp(delta_rot) · R``、``t_new = t + delta_t``，旋转作用在局部几何上。
    """
    info = {"solver_attempted": False, "solver_iterations": 0, "residual_point_count": 0,
            "solver_skip_reason": None, "solver_converged": False,
            "solver_failed": False, "solver_impl": "vectorised"}
    R = np.eye(3) if R0 is None else np.asarray(R0, np.float64).copy()
    t = np.zeros(3) if t0 is None else np.asarray(t0, np.float64).copy()
    P = np.asarray(joints_local, np.float64)
    nj = P.shape[0]

    # 收集有效观测（眼别、关节点、uv、分数）
    eye_id, jid, uvs, wts = [], [], [], []
    for code, eye in enumerate(("L", "R")):
        valid = np.asarray(obs_valid[eye], bool) & np.isfinite(obs_uv[eye]).all(axis=1)
        idx = np.nonzero(valid)[0]
        if idx.size:
            eye_id.append(np.full(idx.size, code, np.int64))
            jid.append(idx.astype(np.int64))
            uvs.append(np.asarray(obs_uv[eye], np.float64)[idx])
            wts.append(np.asarray(obs_score[eye], np.float64)[idx])
    if not eye_id:
        info["solver_skip_reason"] = "insufficient_observation"
        return R, t, info
    eye_id = np.concatenate(eye_id)
    jid = np.concatenate(jid)
    uv_o = np.concatenate(uvs)
    w_o = np.concatenate(wts)
    info["residual_point_count"] = int(eye_id.size)
    if eye_id.size < 4:
        info["solver_skip_reason"] = "insufficient_observation"
        return R, t, info

    info["solver_attempted"] = True
    max_rot = math.radians(max_rot_step_deg)
    masks = {c: (eye_id == c) for c in (0, 1)}
    # 与参照实现保持一致：两目都用参考系的同一个投影（当前 perf 相机在重投影里
    # 不施加右目 0.06 m 基线偏移）。这是已测量配置的既有语义，不在这里改变，
    # 否则优化前后的 A/B 就不可比。等精度阶段启用真正双目重投影时两处一起改。
    for _ in range(iters):
        q = P @ R.T                      # (nj,3) = R·P（旋转后的局部向量）
        pc = q + t[None, :]              # (nj,3) 参考系下的点
        z = pc[:, 2]
        ok_z = z > 1e-4
        zs = np.where(ok_z, z, 1.0)
        u = camera.fx * pc[:, 0] / zs + camera.cx
        v = camera.fy * pc[:, 1] / zs + camera.cy
        duv = np.zeros((nj, 2, 3), np.float64)
        duv[:, 0, 0] = camera.fx / zs
        duv[:, 0, 2] = -camera.fx * pc[:, 0] / (zs * zs)
        duv[:, 1, 1] = camera.fy / zs
        duv[:, 1, 2] = -camera.fy * pc[:, 1] / (zs * zs)
        # 旋转雅可比沿用参照实现的口径：对"含平移的参考系点 pc"取 -skew(pc)。
        # （严格的 -skew(R·P) 会改变数值结果；为保证优化前后 A/B 可比，这里保持一致。）
        Jr = -np.einsum("nij,njk->nik", duv, skew_batch(pc)) * rot_scale
        Jt = duv * trans_scale
        J_all = np.concatenate([Jr, Jt], axis=2)          # (nj,2,6)
        pred_all = np.stack([u, v], axis=1)               # (nj,2)
        rows_r, rows_J, rows_w = [], [], []
        for code in (0, 1):
            m = masks[code] & ok_z[jid]
            if not m.any():
                continue
            jj = jid[m]
            rows_r.append(pred_all[jj] - uv_o[m])
            rows_J.append(J_all[jj])
            rows_w.append(w_o[m])
        if not rows_r:
            info["solver_skip_reason"] = "insufficient_observation"
            break
        r = np.concatenate(rows_r)                        # (N,2)
        Jm = np.concatenate(rows_J)                       # (N,2,6)
        w = np.concatenate(rows_w)
        if r.shape[0] < 2:
            info["solver_skip_reason"] = "insufficient_observation"
            break
        rw = huber_weight(r, huber_px) * w[:, None]       # (N,2)
        Jf = Jm.reshape(-1, 6)
        rf = r.reshape(-1)
        wf = rw.reshape(-1)
        sw = np.sqrt(np.maximum(wf, 0.0))
        Jw = Jf * sw[:, None]
        H = Jw.T @ Jw + damping * np.eye(6)
        g = Jw.T @ (rf * sw)
        try:
            delta = -np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            info["solver_failed"] = True
            info["solver_skip_reason"] = "linear_solve_failed"
            break
        if not np.all(np.isfinite(delta)):
            info["solver_failed"] = True
            info["solver_skip_reason"] = "non_finite_update"
            break
        dw = delta[:3] / rot_scale
        dt = delta[3:] / trans_scale
        nw = np.linalg.norm(dw)
        if nw > max_rot:
            dw *= max_rot / nw
        nt = np.linalg.norm(dt)
        if nt > max_trans_step:
            dt *= max_trans_step / nt
        R = exp_so3(dw) @ R
        t = t + dt
        info["solver_iterations"] += 1
    info["solver_converged"] = (info["solver_iterations"] >= iters
                                and not info["solver_failed"])
    return R, t, info


def _solve_rigid_root_ref(camera, joints_local, obs_uv, obs_score, obs_valid,
                          R0=None, t0=None, iters=3, huber_px=5.0,
                          rot_scale=0.2, trans_scale=0.05, damping=1e-3,
                          max_trans_step=0.05, max_rot_step_deg=10.0):
    """逐点 Python 循环版（仅作向量化实现的等价性参照，热路径不要用）。"""
    info = {"solver_attempted": False, "solver_iterations": 0, "residual_point_count": 0,
            "solver_skip_reason": None, "solver_converged": False,
            "solver_failed": False}
    R = np.eye(3) if R0 is None else np.asarray(R0, np.float64).copy()
    t = np.zeros(3) if t0 is None else np.asarray(t0, np.float64).copy()
    P = np.asarray(joints_local, np.float64)

    # effective observations: score > 0.3 and finite
    use = []
    for eye in ("L", "R"):
        m = np.asarray(obs_valid[eye], bool) & np.isfinite(obs_uv[eye]).all(axis=1)
        idx = np.nonzero(m)[0]
        for j in idx:
            use.append((eye, int(j)))
    info["residual_point_count"] = len(use)
    if len(use) < 4:
        info["solver_skip_reason"] = "insufficient_observation"
        return R, t, info

    info["solver_attempted"] = True
    max_rot = math.radians(max_rot_step_deg)
    for _ in range(iters):
        J = np.zeros((2 * len(use), 6), np.float64)
        r = np.zeros((2 * len(use),), np.float64)
        wts = np.zeros((2 * len(use),), np.float64)
        row = 0
        for eye, j in use:
            pc = R @ P[j] + t
            z = pc[2]
            if z <= 1e-4:
                row += 2
                continue
            u = camera.fx * pc[0] / z + camera.cx
            v = camera.fy * pc[1] / z + camera.cy
            du = u - obs_uv[eye][j, 0]
            dv = v - obs_uv[eye][j, 1]
            r[row] = du
            r[row + 1] = dv
            w = huber_weight(np.array([du, dv]), huber_px) * float(obs_score[eye][j])
            wts[row] = w[0]
            wts[row + 1] = w[1]
            # d(u,v)/d(delta_rot) = d(u,v)/d(pc) @ (-[pc]_x) ; scale-normalised columns
            duv = np.array([[camera.fx / z, 0.0, -camera.fx * pc[0] / (z * z)],
                            [0.0, camera.fy / z, -camera.fy * pc[1] / (z * z)]], np.float64)
            Jr = duv @ (-skew(pc)) * rot_scale
            Jt = duv * trans_scale
            J[row, :3] = Jr[0]
            J[row, 3:] = Jt[0]
            J[row + 1, :3] = Jr[1]
            J[row + 1, 3:] = Jt[1]
            row += 2
        Jw = J * np.sqrt(wts)[:, None]
        rw = r * np.sqrt(wts)
        H = Jw.T @ Jw + damping * np.eye(6)
        g = Jw.T @ rw
        try:
            delta = -np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            info["solver_failed"] = True
            info["solver_skip_reason"] = "linear_solve_failed"
            break
        if not np.all(np.isfinite(delta)):
            info["solver_failed"] = True
            info["solver_skip_reason"] = "non_finite_update"
            break
        dw = delta[:3] / rot_scale
        dt = delta[3:] / trans_scale
        nw = np.linalg.norm(dw)
        if nw > max_rot:
            dw *= max_rot / nw
        nt = np.linalg.norm(dt)
        if nt > max_trans_step:
            dt *= max_trans_step / nt
        R = exp_so3(dw) @ R
        t = t + dt
        info["solver_iterations"] += 1
    info["solver_converged"] = info["solver_iterations"] >= iters and not info["solver_failed"]
    return R, t, info


# ---------------------------------------------------------------------------
# v2：按评审意见修正的 rigid-root
#
# 与 v1/ref 的三处语义差别（都是修正，不是"另一个口味"）：
#   1. 每目施加自己的外参 camera.R[eye] / camera.t[eye]（右目基线进入残差）；
#   2. 旋转雅可比用 -skew(R·P)（绕局部几何旋转），并左乘该目外参旋转；
#   3. 变量按 rot_scale/trans_scale 归一化求解后，**乘**回尺度恢复世界增量
#      （v1/ref 是除以尺度，导致增量被放大、经常顶到限幅）。
# 另：有效关节数按**不同 joint id** 统计；收敛性单独记录（仍固定执行 iters 次更新）。
# ---------------------------------------------------------------------------
def _project_eye(camera, eye, X):
    """参考系点 X (N,3) -> 该目像素 (u,v) 与深度 z。"""
    p = X @ camera.R[eye].T + camera.t[eye]
    z = p[:, 2]
    zs = np.where(np.abs(z) < 1e-9, 1e-9, z)
    u = camera.fx * p[:, 0] / zs + camera.cx
    v = camera.fy * p[:, 1] / zs + camera.cy
    return u, v, z, p


def solve_rigid_root_v2(camera, joints_local, obs_uv, obs_score, obs_valid,
                        R0=None, t0=None, iters=3, huber_px=5.0,
                        rot_scale=0.2, trans_scale=0.05, damping=1e-3,
                        max_trans_step=0.05, max_rot_step_deg=10.0,
                        step_tol=1e-4, workspace=None, timeline=None):
    """Rigid-root v2（修正版）。

    约定：``R_new = Exp(dw)·R``、``t_new = t + dw_t``；旋转作用在**局部几何**上，
    局部点应为 wrist-relative（见 mano_cpu.forward(wrist_relative=True)）。
    """
    mark = timeline.marker() if timeline is not None else lambda stage: None
    info = {"solver_attempted": False, "solver_iterations": 0, "residual_point_count": 0,
            "distinct_joints": 0, "solver_skip_reason": None, "solver_converged": False,
            "solver_failed": False, "solver_impl": "v2",
            "solver_rms_px_first": None, "solver_rms_px_final": None,
            "solver_last_step_norm": None}
    R = np.eye(3) if R0 is None else np.asarray(R0, np.float64).copy()
    t = np.zeros(3) if t0 is None else np.asarray(t0, np.float64).copy()
    P = np.asarray(joints_local, np.float64)

    eye_id, jid, uvs, wts = [], [], [], []
    for code, eye in enumerate(("L", "R")):
        valid = np.asarray(obs_valid[eye], bool) & np.isfinite(obs_uv[eye]).all(axis=1)
        idx = np.nonzero(valid)[0]
        if idx.size:
            eye_id.append(np.full(idx.size, code, np.int64))
            jid.append(idx.astype(np.int64))
            uvs.append(np.asarray(obs_uv[eye], np.float64)[idx])
            wts.append(np.asarray(obs_score[eye], np.float64)[idx])
    if not eye_id:
        info["solver_skip_reason"] = "insufficient_observation"
        return R, t, info
    eye_id = np.concatenate(eye_id)
    jid = np.concatenate(jid)
    uv_o = np.concatenate(uvs)
    w_o = np.concatenate(wts)
    info["residual_point_count"] = int(eye_id.size)
    info["distinct_joints"] = int(np.unique(jid).size)
    if info["distinct_joints"] < 4:
        info["solver_skip_reason"] = "insufficient_distinct_joints"
        return R, t, info

    info["solver_attempted"] = True
    max_rot = math.radians(max_rot_step_deg)
    masks = {c: (eye_id == c) for c in (0, 1)}
    if workspace is not None and not workspace:
        workspace.update(H=np.empty((6, 6)), g=np.empty(6), eye=np.eye(6))
    eyes = ("L", "R")
    last_norm = None
    mark("root_observations")

    for it in range(iters):
        q = P @ R.T                       # R·P（旋转后的局部几何，不含平移）
        X = q + t[None, :]                # 参考系点
        rows_r, rows_J, rows_w = [], [], []
        for code in (0, 1):
            eye = eyes[code]
            m = masks[code]
            if not m.any():
                continue
            u, v, z, p = _project_eye(camera, eye, X)
            ok = z > 1e-4
            zs = np.where(ok, z, 1.0)
            duv = np.zeros((P.shape[0], 2, 3), np.float64)
            duv[:, 0, 0] = camera.fx / zs
            duv[:, 0, 2] = -camera.fx * p[:, 0] / (zs * zs)
            duv[:, 1, 1] = camera.fy / zs
            duv[:, 1, 2] = -camera.fy * p[:, 1] / (zs * zs)
            Re = camera.R[eye]
            # d(Re·X)/dw = Re · (−skew(R·P))
            rot_part = -np.einsum("cd,ndb->ncb", Re, skew_batch(q))
            Jr = np.einsum("nij,njk->nik", duv, rot_part) * rot_scale
            Jt = np.einsum("nij,jk->nik", duv, Re) * trans_scale
            J = np.concatenate([Jr, Jt], axis=2)          # (nj,2,6)
            sel = m & ok[jid]
            if not sel.any():
                continue
            jj = jid[sel]
            pred = np.stack([u[jj], v[jj]], axis=1)
            rows_r.append(pred - uv_o[sel])
            rows_J.append(J[jj])
            rows_w.append(w_o[sel])
        if not rows_r:
            info["solver_skip_reason"] = "all_points_behind_camera"
            break
        r = np.concatenate(rows_r)
        Jm = np.concatenate(rows_J)
        w = np.concatenate(rows_w)
        if r.shape[0] < 2:
            info["solver_skip_reason"] = "insufficient_observation"
            break
        rms = float(np.sqrt((w * (r ** 2).sum(axis=1)).sum() / max(w.sum(), 1e-12)))
        if it == 0:
            info["solver_rms_px_first"] = rms
        rw = huber_weight(r, huber_px) * w[:, None]
        Jf = Jm.reshape(-1, 6)
        rf = r.reshape(-1)
        wf = rw.reshape(-1)
        sw = np.sqrt(np.maximum(wf, 0.0))
        mark("root_jacobian")
        Jw = Jf * sw[:, None]
        if workspace is None:
            H = Jw.T @ Jw + damping * np.eye(6)
            g = Jw.T @ (rf * sw)
        else:
            H, g = workspace["H"], workspace["g"]
            np.einsum("ni,nj->ij", Jw, Jw, out=H)
            H += damping * workspace["eye"]
            np.einsum("ni,n->i", Jw, rf * sw, out=g)
        mark("root_equations")
        try:
            delta = -np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            info["solver_failed"] = True
            info["solver_skip_reason"] = "linear_solve_failed"
            break
        mark("root_linear_solve")
        if not np.all(np.isfinite(delta)):
            info["solver_failed"] = True
            info["solver_skip_reason"] = "non_finite_update"
            break
        # 归一化增量 -> 世界增量（乘回尺度）
        dw = rot_scale * delta[:3]
        dt = trans_scale * delta[3:]
        nw = float(np.linalg.norm(dw))
        if nw > max_rot:
            dw *= max_rot / nw
        nt = float(np.linalg.norm(dt))
        if nt > max_trans_step:
            dt *= max_trans_step / nt
        last_norm = float(max(nw / max_rot, nt / max_trans_step))
        R = exp_so3(dw) @ R
        t = t + dt
        info["solver_iterations"] += 1
        info["solver_last_step_norm"] = last_norm
        mark("root_update")

    # 收敛性单独判定：固定执行 iters 次，收敛只作为诊断
    if info["solver_iterations"] > 0 and last_norm is not None:
        q = P @ R.T
        X = q + t[None, :]
        rr, ww = [], []
        for code in (0, 1):
            eye = eyes[code]
            m = masks[code]
            if not m.any():
                continue
            u, v, z, _p = _project_eye(camera, eye, X)
            jj = jid[m]
            okk = z[jj] > 1e-4
            if not okk.any():
                continue
            pred = np.stack([u[jj][okk], v[jj][okk]], axis=1)
            rr.append(pred - uv_o[m][okk])
            ww.append(w_o[m][okk])
        if rr:
            rr = np.concatenate(rr)
            ww = np.concatenate(ww)
            info["solver_rms_px_final"] = float(
                np.sqrt((ww * (rr ** 2).sum(axis=1)).sum() / max(ww.sum(), 1e-12)))
        info["solver_converged"] = bool(
            info["solver_iterations"] >= iters and not info["solver_failed"]
            and last_norm is not None and last_norm < 1e-1
            and info["solver_rms_px_final"] is not None
            and info["solver_rms_px_final"] <= (info["solver_rms_px_first"] or 0.0) + 1e-9)
    return R, t, info


class EmaFilter(object):
    """Causal EMA over the predicted parameters (alpha fixed, per plan §7.4)."""

    def __init__(self, alpha_trans=0.5, alpha_ang=0.5, alpha_shape=0.05,
                 alpha_root=0.5, reset_gap_s=0.5):
        self.a_t = alpha_trans
        self.a_a = alpha_ang
        self.a_s = alpha_shape
        self.a_r = alpha_root
        self.reset_gap_s = reset_gap_s
        self.state = {}

    def update(self, key, now_s, t, rvec_R, ang, beta, is_right):
        st = self.state.get(key)
        if st is None or (now_s - st["t_last"]) > self.reset_gap_s or st["is_right"] != is_right:
            self.state[key] = {"t": np.array(t, np.float64), "R": np.array(rvec_R, np.float64),
                               "ang": np.array(ang, np.float64), "beta": np.array(beta, np.float64),
                               "t_last": now_s, "is_right": is_right, "updates": 1}
            return self.state[key], True
        st["t"] = st["t"] + self.a_t * (np.asarray(t, np.float64) - st["t"])
        st["ang"] = st["ang"] + self.a_a * (np.asarray(ang, np.float64) - st["ang"])
        st["beta"] = st["beta"] + self.a_s * (np.asarray(beta, np.float64) - st["beta"])
        st["R"] = log_so3(slerp(exp_so3(st["R"]), exp_so3(np.asarray(rvec_R, np.float64)), self.a_r))
        st["t_last"] = now_s
        st["updates"] += 1
        return st, False

    def drop(self, key):
        self.state.pop(key, None)


def build_collision_proxy(joints, radius=SPHERE_RADIUS_M):
    """21 spheres + capsules on the skeleton edges (parameters only)."""
    joints = np.asarray(joints, np.float64)
    spheres = [{"center": joints[i].tolist(), "radius": radius} for i in range(joints.shape[0])]
    capsules = []
    for a, b in SKELETON_EDGES:
        pa, pb = joints[a], joints[b]
        capsules.append({"a": pa.tolist(), "b": pb.tolist(), "radius": radius,
                         "length": float(np.linalg.norm(pb - pa))})
    return {"spheres": spheres, "capsules": capsules,
            "radius_m": radius, "collision_detection_executed": COLLISION_DETECTION_EXECUTED,
            "stage": "collision_proxy_build"}

# ---------------------------------------------------------------------------
# 自测（评审建议的验收项）：python geometry.py
#   1) 解析 Jacobian 对有限差分
#   2) 精确真值输入保持不动（v1/ref 在这一点上是反例）
#   3) 小扰动下残差下降
#   4) 非零外参（右目基线）下仍收敛
#   5) 退化输入（关节 id 不足 / 全部在相机后方）
# ---------------------------------------------------------------------------
def _make_case(rng, noise_px=0.0, t_z=0.6):
    P = rng.normal(0, 0.03, (21, 3))
    R_true = exp_so3(rng.normal(0, 0.15, 3))
    t_true = np.array([rng.normal(0, 0.02), rng.normal(0, 0.02), t_z + rng.normal(0, 0.05)])
    X = P @ R_true.T + t_true
    return P, R_true, t_true, X


def _obs_from(cam, X, rng, noise_px):
    obs_uv, obs_score, obs_valid = {}, {}, {}
    for eye in ("L", "R"):
        u, v, _z, _p = _project_eye(cam, eye, X)
        uv = np.stack([u, v], axis=1)
        if noise_px:
            uv = uv + rng.normal(0, noise_px, uv.shape)
        obs_uv[eye] = uv
        obs_score[eye] = np.full(X.shape[0], 0.9)
        obs_valid[eye] = np.ones(X.shape[0], bool)
    return obs_uv, obs_score, obs_valid


def _selftest():
    import time as tm
    ok = True
    rng = np.random.default_rng(42)
    cam = PerfCamera(DEFAULT_CAMERA)

    # 1) 有限差分校验解析 Jacobian
    P, R_true, t_true, X = _make_case(rng)
    obs_uv, obs_score, obs_valid = _obs_from(cam, X, rng, 0.0)
    R = exp_so3(np.array([0.1, -0.2, 0.05]))
    t = t_true.copy()
    h = 1e-6
    worst = 0.0
    for k in range(6):
        def resid(Rx, tx):
            Xx = P @ Rx.T + tx[None, :]
            out = []
            for eye in ("L", "R"):
                u, v, _z, _p = _project_eye(cam, eye, Xx)
                out.append(np.stack([u, v], axis=1))
            return np.stack(out, axis=0)          # (2,21,2)
        base = resid(R, t)
        if k < 3:
            dvec = np.zeros(3)
            dvec[k] = h
            Rp = exp_so3(dvec) @ R
            num = (resid(Rp, t) - base) / h
        else:
            tvec = t.copy()
            tvec[k - 3] += h
            num = (resid(R, tvec) - base) / h
        # 解析：只取左目第 0 个点的 u 分量做抽查
        q = P @ R.T
        Xc = q + t[None, :]
        u_, v_, z_, p_ = _project_eye(cam, "L", Xc)
        duv = np.zeros((3, 3), np.float64)
        duv[0, 0] = cam.fx / z_[0]
        duv[0, 2] = -cam.fx * p_[0, 0] / (z_[0] ** 2)
        Re = cam.R["L"]
        if k < 3:
            rot_part = -np.einsum("cd,ndb->ncb", Re, skew_batch(q))[0]   # (3,3)
            ana = duv[0] @ rot_part                                      # (3,) d u / d w
            ana_k = float(ana[k])
        else:
            ana = duv[0] @ Re                                            # (3,) d u / d t
            ana_k = float(ana[k - 3])
        worst = max(worst, float(abs(ana_k - float(num[0, 0, 0]))))
    print("[1] Jacobian vs finite-diff, worst |ana-num| = %.3e  %s"
          % (worst, "OK" if worst < 1e-5 else "BAD"))
    ok &= worst < 1e-5

    # 2) 精确真值输入 -> 不应移动
    P, R_true, t_true, X = _make_case(rng)
    obs_uv, obs_score, obs_valid = _obs_from(cam, X, rng, 0.0)
    R, t, info = solve_rigid_root_v2(cam, P, obs_uv, obs_score, obs_valid,
                                    R0=R_true, t0=t_true)
    dt_err = float(np.abs(t - t_true).max())
    dR_err = float(np.abs(R - R_true).max())
    print("[2] fixed point at truth: dt %.3e m, dR %.3e, rms %.3e px  %s"
          % (dt_err, dR_err, info["solver_rms_px_final"] or 0.0,
             "OK" if dt_err < 1e-6 and dR_err < 1e-6 else "BAD"))
    ok &= dt_err < 1e-6 and dR_err < 1e-6

    # 3) 小扰动 -> 残差下降、收敛到真值附近
    t0 = t_true + np.array([0.01, -0.01, 0.02])
    R0 = exp_so3(np.array([0.03, -0.02, 0.01])) @ R_true
    R, t, info = solve_rigid_root_v2(cam, P, obs_uv, obs_score, obs_valid, R0=R0, t0=t0)
    print("[3] small perturbation: rms %.3f -> %.3f px, iters %d, step_norm %.2e, dt_err %.4f m  %s"
          % (info["solver_rms_px_first"], info["solver_rms_px_final"],
             info["solver_iterations"], info["solver_last_step_norm"] or 0.0,
             float(np.abs(t - t_true).max()),
             "OK" if (info["solver_rms_px_final"] < 5.0 and dt_err < 0.01) else "CHECK"))
    ok &= info["solver_rms_px_final"] is not None and info["solver_rms_px_final"] < 5.0

    # 4) 带噪声 + 非零外参：残差应下降且不发散
    obs_uv, obs_score, obs_valid = _obs_from(cam, X, rng, 2.0)
    t0 = t_true + np.array([0.02, 0.015, 0.03])
    R, t, info = solve_rigid_root_v2(cam, P, obs_uv, obs_score, obs_valid, R0=R_true @ exp_so3(np.array([0.05, 0.0, 0.0])), t0=t0)
    good = (info["solver_rms_px_final"] is not None
            and info["solver_rms_px_final"] <= info["solver_rms_px_first"])
    print("[4] noisy + baseline: rms %.3f -> %.3f px, dt_err %.4f m  %s"
          % (info["solver_rms_px_first"], info["solver_rms_px_final"],
             float(np.abs(t - t_true).max()), "OK" if good else "BAD"))
    ok &= good

    # 5) 退化输入
    P, R_true, t_true, X = _make_case(rng)
    obs_uv, obs_score, obs_valid = _obs_from(cam, X, rng, 0.0)
    m = np.zeros(21, bool); m[:2] = True          # 只有 2 个不同关节
    _R, _t, i5 = solve_rigid_root_v2(cam, P, {k: v for k, v in obs_uv.items()},
                                     obs_score, {"L": m, "R": m})
    behind = {"L": obs_uv["L"], "R": obs_uv["R"]}
    _R, _t, i6 = solve_rigid_root_v2(cam, P, behind, obs_score,
                                     {"L": np.ones(21, bool), "R": np.ones(21, bool)},
                                     R0=np.eye(3), t0=np.array([0.0, 0.0, -1.0]))
    print("[5] degenerate: distinct=%d skip=%r | behind-camera iters=%d rms=%s"
          % (i5["distinct_joints"], i5["solver_skip_reason"],
             i6["solver_iterations"], i6["solver_rms_px_final"]))
    ok &= (i5["solver_skip_reason"] == "insufficient_distinct_joints")

    # 6) 与旧实现的差异（记录，不要求相等）
    P, R_true, t_true, X = _make_case(rng)
    obs_uv, obs_score, obs_valid = _obs_from(cam, X, rng, 0.0)
    a = tm.perf_counter()
    R1, t1, i1 = solve_rigid_root(cam, P, obs_uv, obs_score, obs_valid, R0=R_true, t0=t_true)
    b = tm.perf_counter()
    R2, t2, i2 = solve_rigid_root_v2(cam, P, obs_uv, obs_score, obs_valid, R0=R_true, t0=t_true)
    c = tm.perf_counter()
    print("[6] v1 vs v2 (same exact input): v1 dt %.4f m rms %.2f px (%.2f ms) | v2 dt %.2e m rms %.2e px (%.2f ms)"
          % (float(np.abs(t1 - t_true).max()), i1.get("solver_rms_px_final") or 0.0, (b - a) * 1e3,
             float(np.abs(t2 - t_true).max()), i2.get("solver_rms_px_final") or 0.0, (c - b) * 1e3))
    print("SELFTEST:", "PASS" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    _selftest()
