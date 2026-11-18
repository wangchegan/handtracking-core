"""回放包（--replay-bundle）的字段契约测试。

`runtime/run_hand_pipeline_perf.py` 在 replay 分支里直接按下标取这 7 个字段，
所以这里把它们的名字、形状、dtype 与左右目几何关系固定下来：
任何一处漂移都会让 `--replay` 在没有板卡的情况下再也跑不起来。

夹具由 `tools/make_synthetic_bundle.py` 生成，不含真实拍摄素材。
"""
import unittest
from pathlib import Path

import numpy as np

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "bundle_synthetic.npz"
FULL_HW = (810, 960)
LB_HW = (480, 320)
META = np.array([1.0 / 3.0, 0.0, 70.0], np.float32)


def _best_shift(left, right, y0=300, y1=600, x0=100, x1=860):
    """粗搜让 right 与 left 最贴合的整数位移（dx, dy）。"""
    base = left[y0:y1, x0:x1].astype(np.float32)
    best = None
    for dy in range(-90, 31):
        for dx in range(-16, 17):
            cand = right[y0 + dy:y1 + dy, x0 + dx:x1 + dx].astype(np.float32)
            err = float(np.abs(base - cand).mean())
            if best is None or err < best[2]:
                best = (dx, dy, err)
    return best


class BundleContractTest(unittest.TestCase):
    def setUp(self):
        self.assertTrue(FIXTURE.is_file(), "缺少夹具：python tools/make_synthetic_bundle.py "
                                           "--out tests/fixtures/bundle_synthetic.npz --frames 4")
        self.z = np.load(FIXTURE)
        self.n = int(self.z["n"])

    def test_required_fields(self):
        expected = {"n", "full_l", "full_r", "lb_l", "lb_r", "meta_l", "meta_r"}
        self.assertEqual(set(self.z.keys()), expected)

    def test_frame_count_is_consistent(self):
        self.assertGreaterEqual(self.n, 2)
        for key in ("full_l", "full_r", "lb_l", "lb_r", "meta_l", "meta_r"):
            self.assertEqual(self.z[key].shape[0], self.n, key)

    def test_shapes_and_dtypes(self):
        for key in ("full_l", "full_r"):
            self.assertEqual(self.z[key].shape[1:], FULL_HW, key)
            self.assertEqual(self.z[key].dtype, np.uint8, key)
        for key in ("lb_l", "lb_r"):
            self.assertEqual(self.z[key].shape[1:], LB_HW, key)
            self.assertEqual(self.z[key].dtype, np.uint8, key)
        for key in ("meta_l", "meta_r"):
            self.assertEqual(self.z[key].shape[1:], (3,), key)
            self.assertEqual(self.z[key].dtype, np.float32, key)

    def test_meta_matches_capture_convention(self):
        for key in ("meta_l", "meta_r"):
            for row in self.z[key]:
                np.testing.assert_allclose(row, META, rtol=0, atol=1e-6, err_msg=key)

    def test_frames_are_not_frozen(self):
        full = self.z["full_l"].astype(np.int16)
        self.assertGreater(float(np.abs(full[0] - full[-1]).mean()), 0.5,
                           "连续帧几乎相同，回放会退化成静止画面")

    def test_stereo_pair_has_disparity_and_vertical_offset(self):
        left = self.z["full_l"][0]
        right = self.z["full_r"][0]
        dx, dy, err = _best_shift(left, right)
        self.assertLess(err, 1.0, "左右目无法对齐，说明夹具不是一致的立体像对")
        self.assertLessEqual(abs(dx), 12, "水平视差超出合理范围")
        # dy 参数是 y_left - y_right，夹具默认取 60，与 EpipolarPrior 默认 dy_med 一致
        self.assertEqual(-dy, 60)


if __name__ == "__main__":
    unittest.main()