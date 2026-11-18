"""Schedule a native benchmark fault relative to completion of deployment."""

from datetime import datetime, timezone
from threading import Event, Thread
import time

from .workload_adapter import integer


def timing_window(profile):
    name, p = profile["name"], profile["parameters"]
    if name == "native":
        return 0, None
    if name not in {"delayed", "transient"}:
        raise ValueError(f"Unsupported timing: {name}")
    delay = integer(p, "start_delay_s", 0, 600)
    if name == "delayed":
        if p.get("duration_s") != "native":
            raise ValueError("Delayed faults require native duration")
        return delay, None
    return delay, integer(p, "duration_s", 1, 600)


class FaultTimingAdapter:
    def __init__(self, profile):
        self.delay, self.duration = timing_window(profile)
        self.events = {}
        self.worker = None
        self.error = None
        self.stop = Event()
        self.needs_recovery = False

    def mark(self, event):
        self.events[event] = datetime.now(timezone.utc).isoformat()

    def start(self, inject, recover):
        self.recover = recover
        self.mark("deployment_complete")
        time.sleep(self.delay)
        self.mark("injection_started")
        self.needs_recovery = True
        inject()
        self.mark("injection_returned")
        if self.duration is not None:
            self.worker = Thread(
                target=self._end_window, name="paper-transient-recovery"
            )
            self.worker.start()

    def _end_window(self):
        if not self.stop.wait(self.duration):
            try:
                self._restore()
            except Exception as exc:
                self.error = exc

    def _restore(self):
        if self.needs_recovery:
            self.mark("recovery_started")
            self.recover()
            self.needs_recovery = False
            self.mark("recovery_returned")

    def finish(self, *, abort=False):
        if self.worker is not None:
            if abort:
                self.stop.set()
            self.worker.join()
        self._restore()
        if self.error:
            raise RuntimeError("Scheduled recovery failed") from self.error
