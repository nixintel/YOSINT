import json
import time

from celery import shared_task
from django.core.cache import cache

# Stored as JSON (not pickle): the web container has no torch, so it must never have to
# unpickle objects created in the worker.
WORKERS_KEY = "yosint:workers:json"


def load_workers() -> dict:
    raw = cache.get(WORKERS_KEY)
    try:
        return json.loads(raw) if raw else {}
    except (TypeError, ValueError):
        return {}


@shared_task(bind=True, name="core.worker_info")
def worker_info(self, benchmark: bool = True) -> dict:
    """Runs on a worker: records its device, library versions and benchmark FPS for the status page."""
    from vision.device import benchmark_fps, device_report
    from vision.weights import DEFAULT_DETECT, bundled

    info = device_report()
    info["hostname"] = self.request.hostname
    info["reported_at"] = time.time()
    if benchmark:
        try:
            info["benchmark_fps_640"] = benchmark_fps(str(bundled(DEFAULT_DETECT)), info["device"])
        except Exception as exc:  # report, don't crash the worker
            info["benchmark_error"] = str(exc)
    info = json.loads(json.dumps(info, default=str))
    workers = load_workers()
    workers[info["hostname"]] = info
    cache.set(WORKERS_KEY, json.dumps(workers), None)
    return info
