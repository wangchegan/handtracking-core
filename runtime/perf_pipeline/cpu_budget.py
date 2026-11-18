"""Read-only Linux process-group CPU accounting (v1/v2); no controller writes."""
import os
from pathlib import Path
import time


def proc_stat(text, hz):
    end = text.rfind(")")
    start = text.find("(")
    if start < 0 or end < start:
        raise ValueError("invalid proc stat")
    fields = text[end + 2:].split()  # field 3 onwards; comm can contain spaces/parentheses
    return {"name": text[start + 1:end], "state": fields[0],
            "user_s": int(fields[11]) / hz, "system_s": int(fields[12]) / hz,
            "start_ticks": int(fields[19])}


def text(path):
    try:
        return Path(path).read_text().strip()
    except (OSError, ValueError):
        return None


def kv(value):
    if value is None:
        return {}
    return {a: int(b) for a, b in (line.split() for line in value.splitlines())}


def delta(previous, current, seconds):
    if previous is None or current is None or seconds <= 0:
        return None
    return (current - previous) / seconds if current >= previous else None


def discover_cgroups(pid="self"):
    membership = text("/proc/%s/cgroup" % pid)
    mounts = text("/proc/%s/mountinfo" % pid)
    result = {}
    if not membership or not mounts:
        return result
    for line in membership.splitlines():
        _, controllers, member = line.split(":", 2)
        for mount in mounts.splitlines():
            left, right = mount.split(" - ", 1)
            fields, extra = left.split(), right.split()
            if extra[0] not in ("cgroup", "cgroup2"):
                continue
            is_v2 = extra[0] == "cgroup2" and controllers == ""
            names = set(controllers.split(",")) & set(extra[2].split(","))
            if not is_v2 and not names:
                continue
            root, target = fields[3], fields[4].replace("\\040", " ")
            if member != root and not member.startswith(root.rstrip("/") + "/"):
                continue
            relative = member[len(root):].lstrip("/") if root != "/" else member.lstrip("/")
            path = str(Path(target) / relative)
            for name in (["v2"] if is_v2 else names):
                result[name] = path
    return result


class CpuSampler:
    def __init__(self, pid=None, threads=False):
        self.pid = pid or os.getpid()
        self.threads = threads
        self.hz = os.sysconf("SC_CLK_TCK") if hasattr(os, "sysconf") else 100
        self.groups = discover_cgroups(self.pid)
        self.last = None
        self.previous_threads = {}

    def sample(self):
        now = time.monotonic_ns()
        r = {"cpu_sample_ns": now, "cgroup_paths": self.groups,
             "app_cpu_s": None, "app_user_s": None, "app_system_s": None,
             "cpu_quota_cores": None, "throttle": None, "app_cpu_cores": None,
             "cpu_unavailable_reason": None}
        try:
            if "v2" in self.groups:
                p = Path(self.groups["v2"])
                s = kv(text(p / "cpu.stat"))
                for field, key in (("app_cpu_s", "usage_usec"), ("app_user_s", "user_usec"),
                                   ("app_system_s", "system_usec")):
                    r[field] = s[key] / 1e6 if key in s else None
                q = text(p / "cpu.max")
                if q:
                    quota, period = q.split()
                    r["cpu_quota_cores"] = None if quota == "max" else int(quota) / int(period)
                r["throttle"] = {k: s.get(k) for k in ("nr_periods", "nr_throttled", "throttled_usec")}
                r["cpuset_effective"] = text(p / "cpuset.cpus.effective")
            elif "cpuacct" in self.groups:
                p = Path(self.groups["cpuacct"])
                usage = text(p / "cpuacct.usage")
                r["app_cpu_s"] = int(usage) / 1e9 if usage is not None else None
                s = kv(text(p / "cpuacct.stat"))
                r["app_user_s"] = s.get("user", 0) / self.hz if "user" in s else None
                r["app_system_s"] = s.get("system", 0) / self.hz if "system" in s else None
                if "cpu" in self.groups:
                    p = Path(self.groups["cpu"])
                    quota, period = text(p / "cpu.cfs_quota_us"), text(p / "cpu.cfs_period_us")
                    if quota is not None and period is not None:
                        r["cpu_quota_cores"] = int(quota) / int(period) if int(quota) >= 0 else None
                    s = kv(text(p / "cpu.stat"))
                    r["throttle"] = {"nr_periods": s.get("nr_periods"), "nr_throttled": s.get("nr_throttled"),
                                     "throttled_usec": s["throttled_time"] / 1000 if "throttled_time" in s else None}
            if r["app_cpu_s"] is None:
                r["cpu_unavailable_reason"] = "cgroup CPU counter unavailable"
            r["dedicated_app_group"] = bool(os.environ.get("CPU4_DEDICATED_CGROUP") == "1")
            if not r["dedicated_app_group"]:
                r["cpu_unavailable_reason"] = "group not verified exclusive to application"
            if self.last:
                dt = (now - self.last["cpu_sample_ns"]) / 1e9
                r["app_cpu_cores"] = delta(self.last["app_cpu_s"], r["app_cpu_s"], dt)
            if self.threads:
                result = []
                current = {}
                for task in Path("/proc/%d/task" % self.pid).glob("*"):
                    raw = text(task / "stat")
                    if not raw:
                        continue
                    item = proc_stat(raw, self.hz)
                    item["tid"] = int(task.name)
                    status = text(task / "status") or ""
                    for key in ("Cpus_allowed_list", "voluntary_ctxt_switches", "nonvoluntary_ctxt_switches"):
                        item[key] = next((x.split(":", 1)[1].strip() for x in status.splitlines()
                                          if x.startswith(key + ":")), None)
                    key = (item["tid"], item["start_ticks"])
                    total = item["user_s"] + item["system_s"]
                    prev = self.previous_threads.get(key)
                    item["cpu_cores"] = delta(prev[1], total, (now-prev[0])/1e9) if prev else None
                    current[key] = (now, total)
                    result.append(item)
                self.previous_threads = current
                r["threads"] = result
        except (OSError, ValueError, IndexError) as exc:
            r["cpu_unavailable_reason"] = repr(exc)
        self.last = r
        return r


def summarize_cpu(samples, t0, t1, completed):
    """Counters interpolated at exact requested boundaries; never hide coverage gaps."""
    import numpy as np
    valid = sorted((s for s in samples if s.get("app_cpu_s") is not None),
                   key=lambda s: s["cpu_sample_ns"])
    out = {"window_ns": [t0, t1], "total_cpu_s": None, "mean_cores": None,
           "cpu_s_per_complete_frame": None, "coverage_complete": False,
           "boundary_method": "linear interpolation of cumulative counters; sampled estimate"}
    if len(valid) < 2 or valid[0]["cpu_sample_ns"] > t0 or valid[-1]["cpu_sample_ns"] < t1:
        out["reason"] = "missing samples bracketing window"
        return out
    if any(b["app_cpu_s"] < a["app_cpu_s"] for a, b in zip(valid, valid[1:])):
        out["reason"] = "CPU counter reset"
        return out
    if not all(s.get("dedicated_app_group") for s in valid):
        out["reason"] = "cgroup not verified exclusive to application"
        return out
    times = [s["cpu_sample_ns"] - t0 for s in valid]
    values = [s["app_cpu_s"] for s in valid]
    cpu = float(np.interp(t1-t0, times, values) - np.interp(0, times, values))
    rates = [s["app_cpu_cores"] for s in valid if t0 <= s["cpu_sample_ns"] <= t1
             and s.get("app_cpu_cores") is not None]
    out.update(total_cpu_s=cpu, mean_cores=cpu/((t1-t0)/1e9), coverage_complete=True,
               cpu_s_per_complete_frame=cpu/completed if completed else None,
               p95_cores=float(np.percentile(rates, 95)) if rates else None,
               max_cores=max(rates) if rates else None, over_four_samples=sum(x>4 for x in rates),
               rate_samples=len(rates))
    return out
