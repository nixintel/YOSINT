import os

from celery import Celery
from celery.signals import worker_ready

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "config.settings")

app = Celery("yosint")
app.config_from_object("django.conf:settings", namespace="CELERY")
app.autodiscover_tasks()


@worker_ready.connect
def _report_on_start(sender=None, **kwargs):
    # Publish device info + a quick benchmark as soon as a worker comes up.
    from core.tasks import worker_info
    from mlmodels.tasks import register_bundled

    register_bundled.delay()
    worker_info.delay(benchmark=True)
