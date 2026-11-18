#!/usr/bin/env python3
"""NumPy MANO forward (linear blend skinning) for the X5 CPU side.

Fixed-cost implementation: all constants are loaded once from the exported NPZ
(``mano_right.npz`` + ``mano_mapping.npz``) and never re-read per frame.

Conventions (must stay in sync with the MobileHand backend):
  * input pose is 23 hand angles; the backend's ``Z`` matrix maps them to the
    15x3 MANO articulation angles (no mean pose is added -- MobileHand never
    adds ``hands_mean`` in ``convert_ang_to_pose``)
  * ``rvec`` is the global/root axis-angle, applied as the 16th joint
  * output joints use the standard 21-point order produced by ``remap_joint``
  * geometry is returned in meters, wrist-relative when ``root_translation``
    is None; the root rotation is applied *after* the local geometry so the
    caller can compose root transforms without double-counting
"""

import numpy as np

# standard 21-point order produced by the MANO 16-joint + 5 fingertip remap
JOINT_NAMES = [
    "wrist",
    "thumb_mcp", "thumb_pip", "thumb_dip", "thumb_tip",
    "index_mcp", "index_pip", "index_dip", "index_tip",
    "middle_mcp", "middle_pip", "middle_dip", "middle_tip",
    "ring_mcp", "ring_pip", "ring_dip", "ring_tip",
    "little_mcp", "little_pip", "little_dip", "little_tip",
]
FINGERTIP_JOINTS = [4, 8, 12, 16, 20]
# joints used for the "hand centre" (wrist + the four MCPs), matching the ROI centre
CENTER_JOINTS = [0, 5, 9, 13, 17]


def rodrigues(rvec, eps=1e-8):
    """Axis-angle (3,) or (N,3) -> rotation matrix (...,3,3), matching the
    torch reference implementation in utils_linear_blend_skinning.batch_rodrigues."""
    r = np.asarray(rvec, np.float32)
    single = r.ndim == 1
    if single:
        r = r[None, :]
    ang = np.linalg.norm(r + eps, axis=1, keepdims=True)
    d = r / ang
    cos = np.cos(ang)[:, :, None]      # (N,1,1)
    sin = np.sin(ang)[:, :, None]
    rx, ry, rz = d[:, 0:1], d[:, 1:2], d[:, 2:3]
    z = np.zeros_like(rx)
    K = np.concatenate([z, -rz, ry, rz, z, -rx, -ry, rx, z], axis=1).reshape(-1, 3, 3)
    eye = np.eye(3, dtype=np.float32)[None]
    R = eye + sin * K + (1 - cos) * np.matmul(K, K)
    return R[0] if single else R


class ManoModel:
    """Fixed MANO_RIGHT model with the MobileHand angle mapping."""

    def __init__(self, npz_path, mapping_path, dtype=np.float32):
        d = np.load(npz_path)
        m = np.load(mapping_path)
        self.v_template = d["v_template"].astype(dtype)          # (778,3)
        self.faces = d["f"]                                      # (1538,3)
        self.parents = d["kintree"].astype(np.int64)             # (16,)
        self.shapedirs = d["shapedirs"].astype(dtype)            # (778,3,10)
        self.posedirs = d["posedirs"].astype(dtype)              # (135, 778*3)
        self.j_regressor = d["j_regressor"].astype(dtype)        # (16,778)
        self.weights = d["weights"].astype(dtype)                # (778,16)
        self.Z = m["Z"].astype(dtype)                            # (23,45)
        self.remap_joint = m["remap_joint"].astype(np.int64)     # (21,)
        self.fingertip_vert = m["fingertip_vert"].astype(np.int64)
        self.n_verts = self.v_template.shape[0]
        self.n_joints = self.weights.shape[1]

        # precomputed constants
        self._eye3 = np.eye(3, dtype=dtype)
        # dense skinning weight indexing helper
        self._J_idx = np.arange(self.n_joints)
        self._work = None
        self.timeline = None

    def enable_workspace(self):
        """Single-finisher workspace; outputs remain independently owned."""
        self._work = {
            "shape": np.empty_like(self.v_template),
            "j_rest": np.empty((16, 3), np.float32),
            "pose": np.empty(self.n_verts * 3, np.float32),
            "skin": np.empty((self.n_verts, 16), np.float32),
        }

    # ---------------------------------------------------------------- angles
    def ang_to_pose(self, ang):
        """23 hand angles -> (15,3) MANO articulation angles."""
        return (np.asarray(ang, np.float32) @ self.Z).reshape(15, 3)

    # ------------------------------------------------------------------ LBS
    def forward(self, beta=None, ang=None, pose=None, root_rotation=None,
                root_translation=None, wrist_relative=False):
        """Run LBS.

        beta:  (10,) shape parameters (zeros if None)
        ang:   (23,) MobileHand hand angles  OR
        pose:  (15,3) MANO pose directly (``ang`` takes precedence if both given)
        root_rotation: (3,3) rotation applied about the wrist joint
        root_translation: (3,) translation added last
        wrist_relative: True 时先把腕点平移到原点，返回的 vertices/joints 是
            **腕相对**坐标；此时根旋转的枢轴就是原点（与"绕腕旋转"等价）。
            rigid-root 求解器要求 wrist-relative 输入，否则 R·P+t 与
            R(P−w)+w+t 会相差 w−R·w。
        """
        beta = np.zeros(10, np.float32) if beta is None else np.asarray(beta, np.float32)
        mark = self.timeline.marker() if self.timeline is not None else lambda stage: None
        if ang is not None:
            pose = self.ang_to_pose(ang)
        elif pose is None:
            pose = np.zeros((15, 3), np.float32)
        pose = np.asarray(pose, np.float32).reshape(15, 3)

        # 1) shape blend shapes
        if self._work is None:
            v_shaped = self.v_template + np.einsum("l,vtl->vt", beta, self.shapedirs)
            j_rest = self.j_regressor @ v_shaped
        else:
            v_shaped, j_rest = self._work["shape"], self._work["j_rest"]
            np.einsum("l,vtl->vt", beta, self.shapedirs, out=v_shaped)
            np.add(v_shaped, self.v_template, out=v_shaped)
            np.einsum("jv,vc->jc", self.j_regressor, v_shaped, out=j_rest)
        mark("mano_shape")

        # 2) pose blend shapes (rotations of joints 1..15)
        rvecs = np.concatenate([np.zeros((1, 3), np.float32), pose], axis=0)  # (16,3)
        rmats = rodrigues(rvecs)                                          # (16,3,3)
        pose_feature = (rmats[1:] - self._eye3).reshape(1, -1)            # (1,135)
        if self._work is None:
            pose_offsets = (pose_feature @ self.posedirs).reshape(self.n_verts, 3)
        else:
            np.einsum("i,ij->j", pose_feature[0], self.posedirs, out=self._work["pose"])
            pose_offsets = self._work["pose"].reshape(self.n_verts, 3)
        v_posed = v_shaped + pose_offsets
        mark("mano_pose")

        # 3) kinematic chain
        rel_joints = j_rest.copy()
        rel_joints[1:] -= j_rest[self.parents[1:]]
        transforms = np.zeros((self.n_joints, 4, 4), np.float32)
        transforms[:, :3, :3] = rmats
        transforms[:, :3, 3] = rel_joints
        transforms[:, 3, 3] = 1.0
        chain = [transforms[0]]
        for i in range(1, self.n_joints):
            chain.append(chain[self.parents[i]] @ transforms[i])
        transforms = np.stack(chain)                                      # (16,4,4)
        posed_joints = transforms[:, :3, 3].copy()

        # 4) relative transforms for skinning
        joints_h = np.concatenate([j_rest, np.zeros((self.n_joints, 1), np.float32)], axis=1)
        Jt = np.matmul(transforms, joints_h[:, :, None])[..., 0]          # (16,4)
        rel = transforms.copy()
        rel[:, :, 3] -= Jt
        mark("mano_chain")

        # 5) skin vertices
        if self._work is None:
            T = np.tensordot(self.weights, rel.reshape(self.n_joints, 16), axes=(1, 0))
        else:
            T = self._work["skin"]
            np.einsum("vj,jc->vc", self.weights, rel.reshape(self.n_joints, 16), out=T)
        T = T.reshape(self.n_verts, 4, 4)
        v_homo = np.concatenate([v_posed, np.ones((self.n_verts, 1), np.float32)], axis=1)
        vertices = np.einsum("vij,vj->vi", T, v_homo)[:, :3]
        mark("mano_skinning")

        # 6) 16 joints + 5 fingertip vertices, remapped to the 21-point order
        limbs = np.concatenate([posed_joints, vertices[self.fingertip_vert]], axis=0)  # (21,3)
        joints = limbs[self.remap_joint]

        # 6b) 腕相对化：把腕点移到原点。rigid-root 的 R·P+t 需要这一步，
        #     否则 6) 与 7) 的枢轴不一致（相差 w−R·w）。
        if wrist_relative:
            w = joints[0].copy()
            vertices = vertices - w
            joints = joints - w

        # 7) root transform last. The root rotation must act **about the wrist joint**:
        # in the reference LBS the root transform is [R | j_rest[0]], so a pure root
        # rotation pivots at the wrist, not at the template origin.
        if root_rotation is not None:
            R = np.asarray(root_rotation, np.float32).reshape(3, 3)
            pivot = joints[0].copy()
            vertices = (vertices - pivot) @ R.T + pivot
            joints = (joints - pivot) @ R.T + pivot
        if root_translation is not None:
            t = np.asarray(root_translation, np.float32).reshape(1, 3)
            vertices = vertices + t
            joints = joints + t
        mark("mano_output")
        return vertices.astype(np.float32), joints.astype(np.float32)

    # ------------------------------------------------------------- handedness
    @staticmethod
    def mirror_points(points):
        """左手恢复：对 canonical right 的几何做 x 反射 F=diag(-1,1,1)。"""
        p = np.asarray(points, np.float32).copy()
        p[..., 0] = -p[..., 0]
        return p

    @staticmethod
    def mirror_rotation(R):
        """左手恢复：R_left = F·R_right·F（F 是反射，不是 SO(3) 旋转）。"""
        F = np.diag(np.array([-1.0, 1.0, 1.0], np.float32))
        return (F @ np.asarray(R, np.float32).reshape(3, 3) @ F).astype(np.float32)

    # ------------------------------------------------------------- helpers
    def hand_center(self, joints):
        """Palm centre: mean of wrist and the four MCP joints (metres)."""
        return joints[CENTER_JOINTS].mean(axis=0)

    def joint_rotations(self, ang):
        """(15,3,3) matrices for the exported ``joint_rotations`` field."""
        return rodrigues(self.ang_to_pose(ang))

    def root_rotation_matrix(self, rvec):
        return rodrigues(np.asarray(rvec, np.float32).reshape(3))


def load_mano(perf_dir, dtype=np.float32):
    import os
    return ManoModel(os.path.join(perf_dir, "mano_right.npz"),
                     os.path.join(perf_dir, "mano_mapping.npz"), dtype=dtype)
