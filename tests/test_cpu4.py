from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "runtime"))
"""Host tests; no SDK, camera or root permissions required."""
import sys
import threading
import time
import unittest
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1]
if not (SOURCE / "perf_pipeline").is_dir():
    SOURCE = SOURCE / "x5_calib_capture"
sys.path.insert(0, str(SOURCE))
from perf_pipeline.admission import FrameGate, TrackedEngine
from perf_pipeline.cpu_budget import proc_stat, delta, CpuSampler, summarize_cpu
from run_hand_pipeline_perf import LatestSlot


class Engine:
    faulted = False
    def __init__(self, fail=False):
        self.sequence = 0
        self.live = set()
        self.fail = fail
    def try_submit(self, inputs):
        self.sequence += 1
        self.live.add(self.sequence)
        return self.sequence
    def wait(self, token):
        if self.fail:
            self.faulted = True
            raise TimeoutError("injected timeout")
        self.live.remove(token)
        return [token]


class BudgetTests(unittest.TestCase):
    def test_proc_name(self):
        fields = ["S"] + ["0"] * 49
        fields[11], fields[12], fields[19] = "100", "200", "789"
        parsed = proc_stat("123 (name ) with spaces) " + " ".join(fields), 100)
        self.assertEqual(parsed["name"], "name ) with spaces")
        self.assertEqual(parsed["user_s"] + parsed["system_s"], 3)
        self.assertEqual(parsed["start_ticks"], 789)

    def test_deltas(self):
        self.assertEqual(delta(1, 4, 2), 1.5)
        for a,b,t in [(None,4,1),(4,None,1),(4,1,1),(1,4,0)]:
            self.assertIsNone(delta(a,b,t))

    def test_missing_group(self):
        sampler = CpuSampler()
        sampler.groups = {}
        r = sampler.sample()
        self.assertIsNone(r["app_cpu_s"])
        self.assertIsNotNone(r["cpu_unavailable_reason"])

    def test_same_window(self):
        samples = [{"cpu_sample_ns": i*1000000000, "app_cpu_s": i*3,
                    "app_cpu_cores": 3., "dedicated_app_group": True} for i in range(4)]
        s = summarize_cpu(samples, 500000000, 2500000000, 4)
        self.assertEqual(s["total_cpu_s"], 6)
        self.assertEqual(s["cpu_s_per_complete_frame"], 1.5)
        self.assertEqual(s["mean_cores"], 3)
        samples[2]["app_cpu_s"] = 0
        self.assertFalse(summarize_cpu(samples, 500000000, 2500000000, 4)["coverage_complete"])
        self.assertFalse(summarize_cpu([], 0, 10, 0)["coverage_complete"])

    def test_no_ambiguous_cgroup(self):
        s = [{"cpu_sample_ns": i*1000000000, "app_cpu_s": i,
              "dedicated_app_group": False} for i in range(3)]
        self.assertIsNone(summarize_cpu(s, 0, 2000000000, 1)["total_cpu_s"])


class AdmissionTests(unittest.TestCase):
    def test_release_cohort_boundary(self):
        slot = LatestSlot((100, 200))
        slot.put({"sched_ns": 99})
        slot.put({"sched_ns": 100})  # discarded warmup is not a measured drop
        slot.put({"sched_ns": 150})
        self.assertEqual(slot.get()["sched_ns"], 150)
        slot.put({"sched_ns": 199})
        slot.put({"sched_ns": 200})  # dropped measured frame counted at boundary
        s = slot.snapshot()
        self.assertEqual((s["released"], s["dropped"], s["consumed"], s["pending"]), (3,2,1,0))
        self.assertTrue(s["balanced"])

    def test_cross_model_token_collision(self):
        gate = FrameGate(1)
        frame = gate.acquire(time.monotonic_ns()+1000000000)
        a, b = TrackedEngine(Engine(), "depth", gate), TrackedEngine(Engine(), "mano", gate)
        ta, tb = a.try_submit([]), b.try_submit([])
        self.assertEqual(ta, tb)
        a.wait(ta)
        self.assertEqual(gate.release(frame, drain=True), 1)
        self.assertEqual(gate.snapshot()["pending_tokens"], 0)
        self.assertFalse(b.raw.live)

    def test_failed_wait_retains_frame(self):
        gate = FrameGate(1)
        frame = gate.acquire(time.monotonic_ns()+1000000000)
        engine = TrackedEngine(Engine(True), "depth", gate)
        token = engine.try_submit([])
        with self.assertRaises(TimeoutError):
            engine.wait(token)
        gate.release(frame, drain=True)
        self.assertEqual(gate.snapshot()["active_frames"], 1)
        self.assertEqual(gate.snapshot()["pending_tokens"], 1)
        self.assertIsNone(gate.acquire(time.monotonic_ns()+1000000000))
        with self.assertRaises(RuntimeError):
            engine.try_submit([])

    def test_admission_bound_and_drain(self):
        gate = FrameGate(2)
        one = gate.acquire(time.monotonic_ns()+1000000000)
        two = gate.acquire(time.monotonic_ns()+1000000000)
        admitted = []
        entered = threading.Event()
        def producer():
            entered.set()
            frame = gate.acquire(time.monotonic_ns()+1000000000)
            admitted.append(frame)
            gate.release(frame)
        thread = threading.Thread(target=producer)
        thread.start()
        entered.wait()
        self.assertEqual(gate.snapshot()["active_frames"], 2)
        gate.release(one)
        thread.join(2)
        self.assertFalse(thread.is_alive())
        gate.release(two)
        self.assertEqual(gate.snapshot()["active_frames_peak"], 2)
        self.assertEqual(gate.snapshot()["active_frames"], 0)

    def test_early_return_and_none_token(self):
        gate = FrameGate(1)
        frame = gate.acquire(time.monotonic_ns()+1000000000)
        gate.submitted(None, None)
        gate.release(frame, drain=True)
        self.assertEqual(gate.snapshot()["pending_tokens"], 0)
        with self.assertRaises(RuntimeError):
            gate.release(frame)


if __name__ == "__main__":
    unittest.main(verbosity=2)
