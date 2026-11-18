"""Explicit native geometry backend. Import/compute errors are never hidden."""
import numpy as np
from . import geometry as geo
from .mano_cpu import ManoModel


class NativeMano(ManoModel):
    def __init__(self, npz_path, mapping_path):
        super().__init__(npz_path, mapping_path)
        from . import geometry_native
        self.native = geometry_native.Mano(self.v_template, self.shapedirs, self.posedirs,
            self.j_regressor, self.weights, self.parents, self.remap_joint, self.fingertip_vert)

    def forward(self, beta=None, ang=None, pose=None, root_rotation=None,
                root_translation=None, wrist_relative=False):
        beta = np.zeros(10, np.float32) if beta is None else np.asarray(beta, np.float32)
        if ang is not None: pose = self.ang_to_pose(ang)
        elif pose is None: pose = np.zeros((15, 3), np.float32)
        vertices, joints = self.native.forward(beta, np.asarray(pose, np.float32), wrist_relative)
        if root_rotation is not None:
            pivot = joints[0].copy()
            R = np.asarray(root_rotation, np.float32).reshape(3, 3)
            vertices = (vertices-pivot) @ R.T+pivot
            joints = (joints-pivot) @ R.T+pivot
        if root_translation is not None:
            t = np.asarray(root_translation, np.float32).reshape(1, 3)
            vertices, joints = vertices+t, joints+t
        return vertices.astype(np.float32), joints.astype(np.float32)


def solve_root(camera, joints_local, obs_uv, obs_score, obs_valid, R0=None, t0=None,
               iters=3, huber_px=5., rot_scale=.2, trans_scale=.05, damping=1e-3,
               max_trans_step=.05, max_rot_step_deg=10., step_tol=1e-4,
               workspace=None, timeline=None):
    from . import geometry_native
    return geometry_native.solve_root(np.asarray(joints_local, np.float64),
        np.stack([obs_uv[e] for e in ("L", "R")]),
        np.stack([obs_score[e] for e in ("L", "R")]),
        np.stack([obs_valid[e] for e in ("L", "R")]),
        np.stack([camera.R[e] for e in ("L", "R")]),
        np.stack([camera.t[e] for e in ("L", "R")]),
        np.array([camera.fx, camera.fy, camera.cx, camera.cy]),
        np.eye(3) if R0 is None else np.asarray(R0, np.float64),
        np.zeros(3) if t0 is None else np.asarray(t0, np.float64),
        iters, huber_px, rot_scale, trans_scale, damping, max_trans_step, max_rot_step_deg)
