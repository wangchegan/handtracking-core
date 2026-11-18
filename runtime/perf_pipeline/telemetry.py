#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Telemetry for the X5 full-pipeline performance prototype.

* :class:`EventWriter` -- bounded queue + background thread, batched flushes; a
  full queue is counted and the run is flagged incomplete instead of blocking the
  model threads (plan §8.4).
* :class:`ResourceMonitor` -- 1 Hz sampling of BPU ratio, CPU time/RSS, system
  memory, temperatures and frequencies, using only paths that exist on the
  device. Missing sources are recorded as ``null`` with a reason, never guessed.
* :class:`WindowCounters` -- event counting restricted to ``[t0, t1)`` so FPS is
  never an averaged HUD number.
"""

import json
import os
import queue
import threading
import time
import math
from collections import deque
from contextlib import contextmanager
from .cpu_budget import CpuSampler, proc_stat

BPU_RATIO_CANDIDATES = ["/sys/devices/system/bpu/bpu0/ratio"]
MEMINFO = "/proc/meminfo"
PROC_STAT = "/proc/self/stat"


class StageStats:
    """Whole-run moments and bounded 0.1ms histogram (overflow >6000ms)."""
    def __init__(self):
        self.count = 0
        self.total = self.maximum = 0.
        self.bins = {}

    def add(self, ms):
        self.count += 1
        self.total += ms
        self.maximum = max(self.maximum, ms)
        key = min(60001, max(0, int(math.ceil(ms * 10))))
        self.bins[key] = self.bins.get(key, 0) + 1

    @property
    def storage_bins(self):
        return len(self.bins)

    def summary(self):
        target, seen, p95 = math.ceil(self.count * .95), 0, None
        for key, n in sorted(self.bins.items()):
            seen += n
            if seen >= target:
                p95 = key / 10 if key <= 60000 else None
                break
        return {"n": self.count, "mean_ms": self.total / self.count if self.count else None,
                "p95_ms": p95, "max_ms": self.maximum if self.count else None,
                "quantile_resolution_ms": .1, "overflow_count": self.bins.get(60001, 0)}


class Timeline:
    """Optional streaming spans; CPU is calling-thread time, not BLAS total."""
    def __init__(self, writer=None):
        self.writer = writer
        self.local = threading.local()

    def context(self, **values):
        self.local.values = values

    @contextmanager
    def span(self, stage, **fields):
        if self.writer is None:
            yield
            return
        start, cpu = time.monotonic_ns(), time.thread_time_ns()
        try:
            yield
        finally:
            self.writer.put(dict(getattr(self.local, "values", {}), **fields,
                kind="span", stage=stage, thread_id=threading.get_native_id(),
                start_ns=start, end_ns=time.monotonic_ns(),
                calling_thread_cpu_ns=time.thread_time_ns()-cpu,
                device_start_ns=None, device_end_ns=None))

    def call(self, stage, fn, *args, **kwargs):
        with self.span(stage):
            return fn(*args, **kwargs)

    def marker(self):
        if self.writer is None:
            return lambda stage: None
        clock = [time.monotonic_ns(), time.thread_time_ns()]
        def mark(stage):
            end, cpu = time.monotonic_ns(), time.thread_time_ns()
            self.writer.put(dict(getattr(self.local, "values", {}), kind="span", stage=stage,
                thread_id=threading.get_native_id(), start_ns=clock[0], end_ns=end,
                calling_thread_cpu_ns=cpu-clock[1], device_start_ns=None, device_end_ns=None))
            clock[:] = [end, cpu]
        return mark


def output_stability(frames, t0, t1):
    """Offline analysis: no production retention of full output records."""
    import numpy as np
    times, all_outputs = [], []
    for f in frames:
        if f.get("n_hands") == 2 and f.get("n_hands_ok") == 2 and t0 <= f["t_emit_ns"] < t1:
            all_outputs.append(f["t_emit_ns"])
            if f.get("in_window"):
                times.append(f["t_emit_ns"])
    times.sort()
    all_outputs.sort()
    bins = [0] * int((t1-t0)//10000000000)
    for t in times:
        idx = int((t-t0)//10000000000)
        if idx < len(bins):
            bins[idx] += 1
    gaps = np.diff([t0] + all_outputs + [t1]) / 1e6
    return {"complete_frames": len(times), "fps_10s": [n/10 for n in bins],
            "gap_p95_ms": float(np.percentile(gaps, 95)),
            "gap_p99_ms": float(np.percentile(gaps, 99)),
            "max_no_output_ms": float(max(gaps)), "boundary_gaps_included": True,
            "gap_definition": "all complete two-hand outputs in wall window; boundary gaps clipped"}


def _read_text(path):
    try:
        with open(path, "r") as f:
            return f.read().strip()
    except OSError:
        return None


def _read_int(path):
    v = _read_text(path)
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def host_load():
    """Raw host evidence to distinguish app CPU from system background work.

    Guest fields are excluded because they are already included in user/nice.
    Tick deltas plus cgroup CPU deltas permit offline background estimates.
    """
    out = {"system_loadavg": None, "system_cpu_ticks": None, "system_clock_ticks": None,
           "host_load_unavailable_reason": None}
    reasons = []
    try:
        out["system_clock_ticks"] = os.sysconf("SC_CLK_TCK")
    except (AttributeError, ValueError, OSError) as exc:
        reasons.append("clock ticks: "+str(exc))
    for path, key, parser in (
        ("/proc/loadavg", "system_loadavg", lambda s: [float(x) for x in s.split()[:3]]),
        ("/proc/stat", "system_cpu_ticks", lambda s: [int(x) for x in s.splitlines()[0].split()[1:9]])):
        try:
            value = _read_text(path)
            if value is None: raise ValueError("source unavailable")
            parsed = parser(value)
            if len(parsed) != (3 if key == "system_loadavg" else 8): raise ValueError("incomplete counters")
            out[key] = parsed
        except (ValueError, IndexError) as exc:
            reasons.append(path+": "+str(exc))
    out["host_load_unavailable_reason"] = "; ".join(reasons) if reasons else None
    return out


class EventWriter(object):
    """Buffered JSONL writer with bounded queue and drop accounting."""

    def __init__(self, path, capacity=4096, batch=100, flush_s=1.0):
        self.path = path
        self.q = queue.Queue(maxsize=capacity)
        self.dropped = 0
        self.written = 0
        self.batch = batch
        self.flush_s = flush_s
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self._fh = open(path, "w", buffering=1 << 20)
        self._t.start()

    def put(self, rec):
        try:
            self.q.put_nowait(rec)
            return True
        except queue.Full:
            self.dropped += 1
            return False

    def _run(self):
        buf = []
        last = time.time()
        while not self._stop.is_set() or not self.q.empty():
            try:
                buf.append(self.q.get(timeout=0.2))
            except queue.Empty:
                pass
            now = time.time()
            if buf and (len(buf) >= self.batch or now - last >= self.flush_s or self.q.empty()):
                for rec in buf:
                    self._fh.write(json.dumps(rec, separators=(",", ":")) + "\n")
                self.written += len(buf)
                buf = []
                self._fh.flush()
                last = now
        if buf:
            for rec in buf:
                self._fh.write(json.dumps(rec, separators=(",", ":")) + "\n")
            self.written += len(buf)
        self._fh.flush()

    def close(self):
        self._stop.set()
        self._t.join(timeout=5.0)
        try:
            self._fh.close()
        except Exception:  # noqa: BLE001
            pass


class ResourceMonitor(object):
    """1 Hz sampling thread; every source is probed, missing ones stay null."""

    def __init__(self, writer, interval_s=1.0, proc_pid=None, resources_path=None, threads=False):
        self.writer = writer
        self.interval = interval_s
        self.pid = proc_pid or os.getpid()
        self.cpu_sampler = CpuSampler(self.pid, threads)
        # Bound history to >one hour at 1Hz. Longer runs fail coverage explicitly
        # rather than retaining diagnostic data indefinitely or guessing totals.
        self.cpu_samples = deque(maxlen=4096)
        self.resources = open(resources_path, "w", buffering=1) if resources_path else None
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)
        self.samples = 0
        self.sources = self._probe_sources()
        self._last_cpu = self._proc_cpu_s()
        self._last_wall = time.monotonic()
        self._t.start()

    def _probe_sources(self):
        s = {"bpu_ratio_path": None, "cpu_freq_path": None, "temp_paths": {}}
        for p in BPU_RATIO_CANDIDATES:
            if os.path.exists(p):
                s["bpu_ratio_path"] = p
                break
        for p in ["/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq"]:
            if os.path.exists(p):
                s["cpu_freq_path"] = p
        for i in range(4):
            p = "/sys/class/thermal/thermal_zone%d/temp" % i
            if os.path.exists(p):
                s["temp_paths"]["thermal_zone%d" % i] = p
        s["meminfo"] = os.path.exists(MEMINFO)
        return s

    def _proc_cpu_s(self):
        try:
            with open("/proc/%d/stat" % self.pid, "r") as f:
                fields = proc_stat(f.read(), os.sysconf("SC_CLK_TCK"))
            return fields["user_s"] + fields["system_s"]
        except Exception:  # noqa: BLE001
            return None

    @staticmethod
    def _rss_kb():
        try:
            with open("/proc/self/status", "r") as f:
                for line in f:
                    if line.startswith("VmRSS:"):
                        return int(line.split()[1])
        except Exception:  # noqa: BLE001
            pass
        return None

    @staticmethod
    def _threads():
        try:
            with open("/proc/self/status", "r") as f:
                for line in f:
                    if line.startswith("Threads:"):
                        return int(line.split()[1])
        except Exception:  # noqa: BLE001
            pass
        return None

    @staticmethod
    def _meminfo():
        out = {}
        txt = _read_text(MEMINFO)
        if not txt:
            return out
        for line in txt.splitlines():
            parts = line.split()
            if len(parts) >= 2 and parts[0].rstrip(":") in ("MemTotal", "MemAvailable", "MemFree"):
                out[parts[0].rstrip(":") + "_kb"] = int(parts[1])
        return out

    def _sample(self):
        rec = {"t_mono_ns": time.monotonic_ns(), "kind": "resource"}
        rec.update(host_load())
        cpu_record = self.cpu_sampler.sample()
        # Retain only counters needed by summarize_cpu, never per-thread lists.
        self.cpu_samples.append({k: v for k, v in cpu_record.items()
                                 if k in ("cpu_sample_ns", "app_cpu_s", "app_cpu_cores", "dedicated_app_group")})
        rec.update(cpu_record)
        ratio = None
        if self.sources["bpu_ratio_path"]:
            ratio = _read_int(self.sources["bpu_ratio_path"])
        rec["bpu_ratio"] = ratio
        rec["bpu_ratio_available"] = ratio is not None
        rec["cpu_freq_khz"] = _read_int(self.sources["cpu_freq_path"]) if self.sources["cpu_freq_path"] else None
        temps = {}
        for name, p in self.sources["temp_paths"].items():
            v = _read_int(p)
            temps[name] = (v / 1000.0) if v is not None else None
        rec["temperatures_c"] = temps
        cpu = self._proc_cpu_s()
        wall = time.monotonic()
        if cpu is not None and self._last_cpu is not None:
            dt = wall - self._last_wall
            rec["proc_cpu_pct_1core"] = (cpu - self._last_cpu) / dt * 100.0
        else:
            rec["proc_cpu_pct_1core"] = None
        self._last_cpu, self._last_wall = cpu, wall
        rec["proc_rss_kb"] = self._rss_kb()
        rec["proc_threads"] = self._threads()
        rec.update(self._meminfo())
        try:
            rec["ncpu"] = os.cpu_count()
        except Exception:  # noqa: BLE001
            rec["ncpu"] = None
        if rec["proc_cpu_pct_1core"] is not None and rec.get("ncpu"):
            rec["proc_cpu_pct_normalised"] = rec["proc_cpu_pct_1core"] / rec["ncpu"]
        if self.resources:
            self.resources.write(json.dumps(rec) + "\n")
        return rec

    def _run(self):
        while not self._stop.wait(self.interval):
            rec = self._sample()
            self.samples += 1
            self.writer.put(rec)

    def close(self):
        self._stop.set()
        self._t.join(timeout=3.0)
        rec = self._sample()
        self.writer.put(rec)
        if self.resources:
            self.resources.close()


class WindowCounters(object):
    """Counters restricted to a measurement window ``[t0, t1)``."""

    def __init__(self):
        self.t0 = None
        self.t1 = None
        self.counts = {}
        self.values = {}

    def start(self, t_ns):
        self.t0 = t_ns

    def stop(self, t_ns):
        self.t1 = t_ns

    def inside(self, t_ns):
        return self.t0 is not None and t_ns >= self.t0 and (self.t1 is None or t_ns < self.t1)

    def add(self, name, t_ns, n=1):
        if self.inside(t_ns):
            self.counts[name] = self.counts.get(name, 0) + n

    def push(self, name, t_ns, value):
        if self.inside(t_ns):
            self.values.setdefault(name, []).append(value)

    def rate(self, name, default=0.0):
        if self.t0 is None or self.t1 is None or self.t1 <= self.t0:
            return default
        return self.counts.get(name, 0) / ((self.t1 - self.t0) / 1e9)

    def percentile(self, name, q, default=None):
        import numpy as np
        v = self.values.get(name)
        if not v:
            return default
        return float(np.percentile(np.asarray(v, np.float64), q))
