import time

import django
from django.conf import settings

from .tasks import load_workers


def system_status(ping: bool = True) -> dict:
    from config.celery import app

    workers = load_workers()
    online = set()
    if ping:
        try:
            for reply in app.control.ping(timeout=1.0) or []:
                online.update(reply.keys())
        except Exception:
            pass
    queued = None
    try:
        import redis

        queued = redis.Redis.from_url(settings.CELERY_BROKER_URL).llen("celery")
    except Exception:
        pass
    now = time.time()
    rows = []
    for name, info in sorted(workers.items()):
        age = int(now - info.get("reported_at", now))
        if name not in online and age > 600:  # old container from a previous run
            continue
        rows.append({**info, "online": name in online, "age_s": age})
    return {
        "version": settings.YOSINT_VERSION,
        "django": django.get_version(),
        "workers": rows,
        "workers_online": len(online),
        "queued_jobs": queued,
    }
