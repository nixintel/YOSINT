import json
import time
from unittest import mock

from django.contrib.auth import get_user_model
from django.core.cache import cache
from django.test import TestCase, override_settings

from core.tasks import WORKERS_KEY

LOCMEM = {"default": {"BACKEND": "django.core.cache.backends.locmem.LocMemCache"}}


@override_settings(CACHES=LOCMEM)
class StatusPageTests(TestCase):
    def test_renders_worker_report_without_torch(self):
        now = time.time()
        cache.set(WORKERS_KEY, json.dumps({
            "worker@live": {"hostname": "worker@live", "device": "cuda:0", "build": "gpu", "requested": "auto",
                            "gpus": [{"index": 0, "name": "Test GPU", "memory_gb": 16}], "torch": "2.x",
                            "reported_at": now, "benchmark_fps_640": 123.4},
            "worker@stale": {"hostname": "worker@stale", "device": "cpu", "reported_at": now - 3600},
        }))
        user = get_user_model().objects.create_user("u", password="pw-123456!")
        self.client.force_login(user)
        with mock.patch("config.celery.app.control.ping", return_value=[{"worker@live": {"ok": "pong"}}]):
            r = self.client.get("/status/")
        self.assertEqual(r.status_code, 200)
        self.assertContains(r, "GPU · cuda:0")
        self.assertContains(r, "123.4 inferences/s")
        self.assertNotContains(r, "worker@stale")
