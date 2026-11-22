"""DFL / dist2bbox / NMS 与 head-split 解码的单元测试。纯 NumPy，不需要板卡与模型。"""

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from runtime.perf_pipeline.yolo_post import (  # noqa: E402
    BINS,
    decode,
    dfl,
    dist2bbox,
    nms_np,
)


class TestDFL(unittest.TestCase):
    def test_flat_logits_returns_mean_bin(self):
        d = np.zeros((4, 16, 3), np.float32)
        out = dfl(d)
        self.assertEqual(out.shape, (4, 3))
        # 均匀分布时，加权和等于 bin 的均值 7.5
        np.testing.assert_allclose(out, 7.5, rtol=0, atol=1e-5)

    def test_one_hot_returns_bin_index(self):
        d = np.full((1, 16, 1), -50.0, np.float32)
        d[0, 3, 0] = 50.0
        np.testing.assert_allclose(dfl(d)[0, 0], 3.0, atol=1e-4)

    def test_rejects_wrong_shape(self):
        with self.assertRaises(ValueError):
            dfl(np.zeros((4, 15, 2), np.float32))

    def test_is_numerically_stable(self):
        # 数值很大时不应产生 nan/inf
        d = np.full((4, 16, 2), 1e4, np.float32)
        self.assertTrue(np.isfinite(dfl(d)).all())


class TestDist2BBox(unittest.TestCase):
    def test_known_value(self):
        ltrb = np.ones((4, 1), np.float32)
        anchor = np.full((2, 1), 10.0, np.float32)
        stride = np.full((1,), 8.0, np.float32)
        np.testing.assert_allclose(
            dist2bbox(ltrb, anchor, stride)[:, 0], [80.0, 80.0, 16.0, 16.0], atol=1e-5
        )

    def test_stride_scales_center_and_size(self):
        ltrb = np.ones((4, 1), np.float32)
        anchor = np.full((2, 1), 10.0, np.float32)
        a = dist2bbox(ltrb, anchor, np.full((1,), 8.0, np.float32))
        b = dist2bbox(ltrb, anchor, np.full((1,), 16.0, np.float32))
        np.testing.assert_allclose(b, a * 2.0, atol=1e-5)


class TestNMS(unittest.TestCase):
    def test_drops_overlapping_keeps_separated(self):
        boxes = np.array(
            [[0, 0, 10, 10], [1, 1, 11, 11], [100, 100, 110, 110]], np.float32
        )
        scores = np.array([0.9, 0.8, 0.7], np.float32)
        keep = nms_np(boxes, scores, 0.45)
        self.assertEqual(list(keep), [0, 2])

    def test_empty_input(self):
        keep = nms_np(np.zeros((0, 4), np.float32), np.zeros((0,), np.float32), 0.45)
        self.assertEqual(keep.size, 0)

    def test_mismatched_lengths_raise(self):
        with self.assertRaises(ValueError):
            nms_np(np.zeros((2, 4), np.float32), np.zeros((3,), np.float32), 0.45)


class TestDecode(unittest.TestCase):
    @staticmethod
    def _inputs(n=4, conf=0.01):
        box_dist = np.zeros((4, 16, n), np.float32)
        cls = np.full((2, n), conf, np.float32)
        kp3 = np.zeros((21, 3, n), np.float32)
        anchor = np.full((2, n), 10.0, np.float32)
        stride = np.full((n,), 8.0, np.float32)
        return box_dist, cls, kp3, anchor, stride

    def test_single_candidate_decodes_expected_box(self):
        box_dist, cls, kp3, anchor, stride = self._inputs()
        cls[0, 0] = 0.9
        out = decode(box_dist, cls, kp3, anchor, stride, conf_thr=0.25)
        self.assertEqual(out["boxes"].shape, (1, 4))
        self.assertEqual(out["kps"].shape, (1, 21, 3))
        self.assertEqual(out["clsids"][0], 0)
        # 平坦分布 -> ltrb 全为 7.5 grid；anchor 10, stride 8
        # cxy=(10,10)*8=80，wh=(15,15)*8=120 -> xyxy 20,20,140,140
        np.testing.assert_allclose(
            out["boxes"][0], [20.0, 20.0, 140.0, 140.0], atol=1e-4
        )
        self.assertEqual(out["stats"]["cand"], 1)
        self.assertEqual(out["stats"]["kept"], 1)

    def test_returns_empty_when_all_below_threshold(self):
        box_dist, cls, kp3, anchor, stride = self._inputs(conf=0.1)
        out = decode(box_dist, cls, kp3, anchor, stride, conf_thr=0.25)
        self.assertEqual(out["boxes"].shape, (0, 4))
        self.assertEqual(out["scores"].shape, (0,))
        self.assertEqual(out["kps"].shape, (0, 21, 3))
        self.assertEqual(out["stats"]["cand"], 0)
        self.assertAlmostEqual(out["stats"]["smax"], 0.1, places=5)

    def test_stats_record_peak_location(self):
        box_dist, cls, kp3, anchor, stride = self._inputs()
        cls[1, 2] = 0.8
        out = decode(box_dist, cls, kp3, anchor, stride, conf_thr=0.25)
        self.assertAlmostEqual(out["stats"]["smax"], 0.8, places=5)
        self.assertEqual(out["stats"]["smax_xy"], (80.0, 80.0))
        self.assertEqual(out["clsids"][0], 1)

    def test_max_cand_caps_candidates(self):
        n = 50
        box_dist, cls, kp3, anchor, stride = self._inputs(n=n, conf=0.9)
        out = decode(box_dist, cls, kp3, anchor, stride, conf_thr=0.25, max_cand=5)
        self.assertLessEqual(out["stats"]["cand"], 5)
        self.assertLessEqual(out["stats"]["kept"], 5)

    def test_rejects_mismatched_anchor(self):
        box_dist, cls, kp3, anchor, stride = self._inputs()
        with self.assertRaises(ValueError):
            decode(box_dist, cls, kp3, anchor[:, :2], stride, conf_thr=0.25)

    def test_rejects_wrong_bin_count(self):
        box_dist, cls, kp3, anchor, stride = self._inputs()
        with self.assertRaises(ValueError):
            decode(box_dist[:, :8], cls, kp3, anchor, stride, conf_thr=0.25)


class TestConstants(unittest.TestCase):
    def test_bins_are_0_to_15(self):
        np.testing.assert_array_equal(BINS, np.arange(16, dtype=np.float32))


if __name__ == "__main__":
    unittest.main()
