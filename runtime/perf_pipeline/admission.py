"""Frame ownership spans submission, CPU finishing and token reclamation."""
import threading
import time


class FrameGate:
    def __init__(self, limit):
        if limit < 1:
            raise ValueError("window must be positive")
        self.limit = limit
        self.cv = threading.Condition()
        self.local = threading.local()
        self.frames = {}
        self.sequence = 0
        self.peak = 0
        self.token_peaks = {}
        self.token_peak = 0
        self.fault = None

    def acquire(self, deadline_ns):
        with self.cv:
            while len(self.frames) >= self.limit and self.fault is None:
                remaining = (deadline_ns - time.monotonic_ns()) / 1e9
                if remaining <= 0:
                    return None
                self.cv.wait(min(remaining, .2))
            if self.fault or time.monotonic_ns() >= deadline_ns:
                return None
            self.sequence += 1
            key = self.sequence
            self.frames[key] = {}
            self.peak = max(self.peak, len(self.frames))
            self.local.frame = key
            return key

    def fail(self, reason):
        with self.cv:
            self.fault = self.fault or str(reason)
            self.cv.notify_all()

    def submitted(self, engine, token):
        if token is None:
            return
        with self.cv:
            frame = self.local.frame
            self.frames[frame][(engine.name, token)] = engine
            counts = {}
            for tokens in self.frames.values():
                for name, _ in tokens:
                    counts[name] = counts.get(name, 0) + 1
            for name, n in counts.items():
                self.token_peaks[name] = max(self.token_peaks.get(name, 0), n)
            self.token_peak = max(self.token_peak, sum(counts.values()))

    def completed(self, name, token):
        with self.cv:
            for tokens in self.frames.values():
                if (name, token) in tokens:
                    del tokens[(name, token)]
                    return
            raise RuntimeError("unowned or duplicate completion: %s/%s" % (name, token))

    def release(self, frame, drain=False, on_release=None):
        with self.cv:
            if frame not in self.frames:
                raise RuntimeError("duplicate frame release")
            outstanding = list(self.frames[frame].items())
        drained = 0
        if drain:
            for (_, token), engine in outstanding:
                if engine.faulted:
                    self.fail("faulted engine has unreclaimed token")
                    continue
                try:
                    engine.wait(token)
                    drained += 1
                except Exception as exc:
                    self.fail(exc)
        with self.cv:
            if self.frames[frame]:
                self.fail("frame retained: tokens still in flight")
            else:
                if on_release is not None:
                    on_release()
                del self.frames[frame]
                self.cv.notify_all()
        return drained

    def snapshot(self):
        with self.cv:
            return {"limit": self.limit, "active_frames": len(self.frames),
                    "active_frames_peak": self.peak, "active_tokens_peak": self.token_peak,
                    "model_tokens_peak": dict(self.token_peaks), "fault": self.fault,
                    "pending_tokens": sum(map(len, self.frames.values()))}


class TrackedEngine:
    def __init__(self, raw, name, gate, trace=None):
        self.raw, self.name, self.gate, self.trace = raw, name, gate, trace

    def __getattr__(self, name):
        return getattr(self.raw, name)

    def try_submit(self, inputs):
        if self.gate.fault:
            raise RuntimeError(self.gate.fault)
        try:
            if self.trace is None:
                token = self.raw.try_submit(inputs)
            else:
                fields = {"model": self.name, "token": None}
                with self.trace.span("submit", fields=fields):
                    token = self.raw.try_submit(inputs)
                    fields["token"] = token
            self.gate.submitted(self, token)
            return token
        except Exception as exc:
            self.gate.fail(exc)
            raise

    def wait(self, token, *args):
        try:
            result = self.raw.wait(token, *args)
            self.gate.completed(self.name, token)
            return result
        except Exception as exc:
            self.gate.fail(exc)
            raise
