#!/usr/bin/env python3
"""Isolated systemd application group; never writes root cgroup controls.

python3 cpu4_launch.py --mode both --output results/run -- ./run.sh ...
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

SOURCE = Path(__file__).resolve().parents[1]
if (SOURCE / "runtime" / "perf_pipeline").is_dir():
    SOURCE = SOURCE / "runtime"
elif not (SOURCE / "perf_pipeline").is_dir():
    SOURCE = SOURCE / "x5_calib_capture"
sys.path.insert(0, str(SOURCE))
from perf_pipeline.cpu_budget import CpuSampler


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=["unlimited", "affinity", "quota", "both"], required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--child", action="store_true")
    p.add_argument("--cpus", default="")
    p.add_argument("command", nargs=argparse.REMAINDER)
    args = p.parse_args()
    cmd = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not cmd:
        p.error("command required")
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    allowed = sorted(os.sched_getaffinity(0))
    selected = [int(x) for x in args.cpus.split(",")] if args.cpus else allowed[:4]
    if args.mode in ("affinity", "both") and len(selected) != 4:
        raise SystemExit("need four allowed CPUs; refusing an incomparable configuration")
    if args.child:
        if args.mode in ("affinity", "both"):
            os.sched_setaffinity(0, selected)
        actual = CpuSampler().sample()
        quota_ok = actual["cpu_quota_cores"] is not None and abs(actual["cpu_quota_cores"]-3.8) < .001
        record = {"mode": args.mode, "command": cmd, "cwd": os.getcwd(),
                  "thread_environment": {k:os.environ.get(k) for k in
                      ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")},
                  "selected_cpus": selected, "effective_affinity": sorted(os.sched_getaffinity(0)),
                  "actual": actual, "quota_verified": quota_ok,
                  "application_group_verified": actual["dedicated_app_group"]}
        (output / "cpu_budget_launch.json").write_text(json.dumps(record, indent=2))
        if args.mode in ("quota", "both") and not quota_ok:
            (output / "NOT_RUN.json").write_text(json.dumps({
                "reason": "requested quota absent or ineffective in child cgroup",
                "actual": actual,
                "hint": "Check CONFIG_RT_GROUP_SCHED and non-root realtime tasks; do not move watchdog automatically"
            }, indent=2))
            raise SystemExit("CPU quota not effective; refusing benchmark")
        os.execvpe(cmd[0], cmd, os.environ)
    systemd = shutil.which("systemd-run")
    manager = Path("/run/systemd/system").is_dir()
    child = [sys.executable, str(Path(__file__).resolve()), "--child", "--mode", args.mode,
             "--output", str(output), "--cpus", ",".join(map(str, selected)), "--"] + cmd
    if not systemd or not manager:
        # Diagnostic only: cannot certify application-wide time budget.
        if args.mode in ("quota", "both"):
            (output / "NOT_RUN.json").write_text(json.dumps({"reason": "systemd manager unavailable; quota unverified"}))
            return 3
        os.environ.pop("CPU4_DEDICATED_CGROUP", None)
        return subprocess.call(child)
    unit = "hand-cpu4-%d-%d" % (os.getpid(), time.time_ns())
    (output/"systemd_unit.json").write_text(json.dumps({"unit":unit}))
    command = [systemd, "--unit=" + unit, "--wait", "--pipe", "--collect",
               "--property=CPUAccounting=yes", "--property=KillMode=control-group",
               "--property=WorkingDirectory=" + os.getcwd(),
               "--setenv=CPU4_DEDICATED_CGROUP=1"]
    for name in ("PATH", "PYTHONPATH", "LD_LIBRARY_PATH", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        if name in os.environ:
            command.append("--setenv=%s=%s" % (name, os.environ[name]))
    if args.mode in ("quota", "both"):
        command += ["--property=CPUQuota=380%", "--property=CPUQuotaPeriodSec=100ms"]
    if args.mode in ("affinity", "both"):
        command += ["--property=CPUAffinity=" + " ".join(map(str, selected))]
        if Path("/sys/fs/cgroup/cgroup.controllers").exists():
            command += ["--property=AllowedCPUs=" + ",".join(map(str, selected))]
    try:
        return subprocess.call(command + child)
    except KeyboardInterrupt:
        subprocess.run(["systemctl", "kill", "--kill-who=main", "--signal=SIGINT", unit], check=False)
        # Allow the target to drain before the service manager's termination path.
        for _ in range(30):
            state=subprocess.run(["systemctl","is-active",unit],capture_output=True,text=True).stdout.strip()
            if state not in ("active","activating","deactivating"):
                break
            time.sleep(1)
        else:
            subprocess.run(["systemctl", "stop", unit], check=False)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
