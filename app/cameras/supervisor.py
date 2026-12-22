"""Keeps one process running per enabled camera: a reconcile loop.

Every few seconds: compare what should run (enabled cameras, within the server's limit) with what does run,
then start the missing, stop the unwanted, restart the changed and back off the crashing. Nothing is sent
"start" or "stop" messages; the database is the single source of truth.
"""

from __future__ import annotations

import logging
import multiprocessing
import time
from dataclasses import dataclass

from django.utils import timezone

from sitesettings.models import SiteSettings

from .models import Camera

log = logging.getLogger("cameras.supervisor")

STABLE_AFTER_S = 600   # a process up this long resets its crash count
MAX_BACKOFF_S = 300


def spawn_camera(camera_id: str):
    from .worker import camera_main

    # spawn, not fork: a forked child would share the parent's database connection and any CUDA state
    proc = multiprocessing.get_context("spawn").Process(target=camera_main, args=(camera_id,),
                                                        name=f"camera-{camera_id[:8]}", daemon=True)
    proc.start()
    return proc


@dataclass
class Running:
    proc: object
    config_hash: str
    started: float


class Supervisor:
    def __init__(self, start_process=spawn_camera, clock=time.monotonic, stop_timeout_s: float = 20.0):
        self.start_process = start_process
        self.clock = clock
        self.stop_timeout_s = stop_timeout_s
        self.running: dict[str, Running] = {}
        self.failures: dict[str, int] = {}
        self.retry_at: dict[str, float] = {}

    def desired(self) -> dict[str, str]:
        """camera id -> config hash, for every camera that should be running now."""
        site = SiteSettings.load()
        if not site.allow_cameras:
            return {}
        cams = list(Camera.objects.filter(enabled=True).select_related("model").order_by("created_at"))
        cams = self._usb_rules(cams, site)
        over = cams[site.max_cameras:]
        if over:
            Camera.objects.filter(pk__in=[c.pk for c in over]).update(
                state=Camera.ERROR, last_seen=timezone.now(), fps_in=0, fps_analysed=0,
                last_error=f"Not started: this server runs at most {site.max_cameras} camera(s) at once.")
        return {str(c.pk): c.config_hash() for c in cams[:site.max_cameras]}

    @staticmethod
    def _usb_rules(cams: list, site) -> list:
        """Drop USB cameras that may not run: turned off server-wide, or a second camera on the same device
        (the oldest keeps it). The others are marked with the reason."""
        keep, taken, blocked = [], {}, {}
        for c in cams:
            if c.kind == Camera.USB:
                if not site.allow_usb_cameras:
                    blocked[c.pk] = "Not started: USB cameras are turned off in Global settings."
                    continue
                if c.url in taken:
                    blocked[c.pk] = f"Not started: '{taken[c.url]}' is already using {c.url}."
                    continue
                taken[c.url] = c.name
            keep.append(c)
        for pk, why in blocked.items():
            Camera.objects.filter(pk=pk).update(state=Camera.ERROR, last_seen=timezone.now(), fps_in=0,
                                                fps_analysed=0, last_error=why)
        return keep

    def reconcile(self) -> None:
        want = self.desired()
        now = self.clock()
        for cid, run in list(self.running.items()):
            if cid not in want or want[cid] != run.config_hash:
                log.info("Stopping camera %s (%s)", cid, "settings changed" if cid in want else "turned off")
                self._stop(cid)
                self.failures.pop(cid, None)
                self.retry_at.pop(cid, None)
                if cid not in want:
                    Camera.objects.filter(pk=cid).update(state=Camera.STOPPED, fps_in=0, fps_analysed=0)
            elif not run.proc.is_alive():
                del self.running[cid]
                n = self.failures[cid] = self.failures.get(cid, 0) + 1
                delay = min(MAX_BACKOFF_S, 5 * 2 ** (n - 1))
                self.retry_at[cid] = now + delay
                log.warning("Camera %s process exited (code %s); restart %d in %ds", cid, run.proc.exitcode, n, delay)
                Camera.objects.filter(pk=cid).update(
                    state=Camera.ERROR, last_seen=timezone.now(), fps_in=0, fps_analysed=0,
                    last_error=f"The camera's process stopped unexpectedly (exit code {run.proc.exitcode}). "
                               f"Restarting in {delay} s.")
            elif now - run.started > STABLE_AFTER_S:
                self.failures.pop(cid, None)

        waiting = []
        for cid, h in want.items():
            if cid in self.running:
                continue
            if now < self.retry_at.get(cid, 0):
                waiting.append(cid)
                continue
            log.info("Starting camera %s", cid)
            self.running[cid] = Running(self.start_process(cid), h, now)
        if waiting:  # keep the heartbeat fresh, so the page shows the error, not "waiting for the service"
            Camera.objects.filter(pk__in=waiting).update(last_seen=timezone.now())

    def _stop(self, cid: str) -> None:
        run = self.running.pop(cid, None)
        if run is None:
            return
        run.proc.terminate()
        run.proc.join(self.stop_timeout_s)
        if run.proc.is_alive():
            log.warning("Camera %s did not stop in %ss; killing it", cid, self.stop_timeout_s)
            run.proc.kill()
            run.proc.join(5)

    def stop_all(self) -> None:
        runs = list(self.running.items())
        for _, run in runs:  # ask them all first, so they shut down in parallel
            run.proc.terminate()
        deadline = time.monotonic() + self.stop_timeout_s
        for cid, run in runs:
            run.proc.join(max(0.1, deadline - time.monotonic()))
            if run.proc.is_alive():
                run.proc.kill()
                run.proc.join(5)
        self.running.clear()
