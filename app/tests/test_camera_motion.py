"""Movement alerts: something moves in an otherwise still scene. The model is optional.

    docker compose run --rm web python manage.py test tests.test_camera_motion      # rules, form, API
    docker compose run --rm worker python manage.py test tests.test_camera_motion   # + a run on a generated video
"""

import importlib.util
import json
import tempfile
import time
import unittest
from pathlib import Path

from django.contrib.auth import get_user_model
from django.test import SimpleTestCase, TestCase, override_settings
from django.urls import reverse

from cameras.models import Camera, CameraEvent
from cameras.services import CameraRejected, set_enabled
from cameras.worker import event_labels
from mlmodels.models import MLModel
from projects.models import Project
from sitesettings.models import SiteSettings
from vision.alerting import MotionTrigger

HAS_CV2 = importlib.util.find_spec("cv2") is not None
TMP = tempfile.mkdtemp()


class MotionTriggerTests(SimpleTestCase):
    def test_one_alert_per_burst_of_movement(self):
        m = MotionTrigger(min_hits=2, window=3, still_s=5)
        self.assertFalse(m.feed(0.0, True))          # one frame is a fluke
        self.assertTrue(m.feed(0.5, True))           # two of three: alert
        for t in (1.0, 1.5, 2.0, 2.5):               # still moving: same burst, no more alerts
            self.assertFalse(m.feed(t, True))
        self.assertFalse(m.feed(3.0, False))         # still for 0.5 s: not re-armed
        self.assertFalse(m.feed(3.5, True))
        self.assertFalse(m.feed(4.0, True))          # movement resumed within still_s: same burst
        for t in (5.0, 7.0, 9.5):
            self.assertFalse(m.feed(t, False))       # still for 5.5 s since the last movement at 4.0
        self.assertFalse(m.feed(10.0, True))
        self.assertTrue(m.feed(10.5, True))          # a new burst

    def test_waits_for_confirmation_within_the_burst(self):
        m = MotionTrigger(min_hits=1, window=1, still_s=5)
        self.assertFalse(m.feed(0.0, True, confirmed=False))  # moving, but the model hasn't seen a person yet
        self.assertFalse(m.feed(0.5, True, confirmed=False))
        self.assertTrue(m.feed(1.0, True, confirmed=True))    # now it has
        self.assertFalse(m.feed(1.5, True, confirmed=True))

    def test_cooldown_spaces_bursts(self):
        m = MotionTrigger(min_hits=1, window=1, still_s=0, cooldown_s=30)
        self.assertTrue(m.feed(0, True))
        self.assertFalse(m.feed(1, False))
        self.assertFalse(m.feed(2, True))   # re-armed, but within the cooldown
        self.assertFalse(m.feed(31, False))
        self.assertTrue(m.feed(32, True))

    def test_event_labels(self):
        motion = {"class_id": -1, "class_name": "motion", "conf": 0.0}
        car = {"class_id": 2, "class_name": "car", "conf": 0.8}
        self.assertEqual(event_labels([motion, motion]), ["motion"])
        self.assertEqual(event_labels([car, motion]), ["motion", "car"])
        self.assertEqual(event_labels([car]), ["car"])


class MotionCameraWebTests(TestCase):
    def setUp(self):
        self.alice = get_user_model().objects.create_user("alice", password="pw-123456!")
        self.project = Project.objects.create(owner=self.alice, name="Yard")
        self.model = MLModel.objects.create(name="COCO", bundled_name="yolo26n.pt", task="detect", status="ready",
                                            class_names={"0": "person", "2": "car"})
        s = SiteSettings.load()
        s.allow_cameras = True
        s.save()
        self.client.force_login(self.alice)

    def form(self, **kw):
        data = {"name": "Yard", "url": "rtsp://10.0.0.5/s1", "trigger": "motion", "model_id": "",
                "motion_method": "mog2", "motion_area_pct": "0.5", "motion_still_s": "10", "conf": "0.4",
                "imgsz": "640", "sample_fps": "2", "min_hits": "2", "window": "3", "cooldown_s": "0",
                "pre_s": "5", "post_s": "5"}
        data.update(kw)
        return data

    def post(self, **kw):
        return self.client.post(reverse("cameras:create", args=[self.project.pk]), self.form(**kw))

    def test_motion_camera_without_a_model(self):
        r = self.post()
        self.assertEqual(r.status_code, 302, r.content.decode()[:3000])
        cam = Camera.objects.get()
        self.assertEqual((cam.trigger, cam.model, cam.classes), (Camera.MOTION, None, []))
        self.assertFalse(cam.needs_model)
        set_enabled(cam, True)  # no model needed to switch it on
        self.assertTrue(cam.enabled)
        page = self.client.get(reverse("cameras:detail", args=[cam.pk])).content.decode()
        self.assertIn("None (movement only)", page)
        self.assertIn("movement", self.client.get(reverse("projects:detail", args=[self.project.pk])).content.decode())

    def test_motion_camera_with_a_model_and_confirmation(self):
        r = self.post(model_id=str(self.model.pk), classes=["0"], motion_require_object="on")
        self.assertEqual(r.status_code, 302, r.content.decode()[:3000])
        cam = Camera.objects.get()
        self.assertTrue(cam.motion_require_object)
        self.assertEqual(cam.classes, [0])
        self.assertTrue(cam.needs_model)

    def test_rules(self):
        r = self.post(trigger="objects")  # object alerts need a model
        self.assertContains(r, "Alerting on objects needs a model")
        r = self.post(motion_require_object="on")  # confirming needs a model too
        self.assertContains(r, "Choose the model that should confirm")
        r = self.post(motion_area_pct="0")
        self.assertEqual(r.status_code, 200)
        self.assertFalse(Camera.objects.exists())

    def test_objects_camera_ignores_require_flag_and_needs_ready_model(self):
        r = self.post(trigger="objects", model_id=str(self.model.pk), motion_require_object="on")
        self.assertEqual(r.status_code, 302)
        cam = Camera.objects.get()
        self.assertFalse(cam.motion_require_object)
        MLModel.objects.filter(pk=self.model.pk).update(status="failed")
        cam.refresh_from_db()
        with self.assertRaises(CameraRejected):
            set_enabled(cam, True)

    def test_api(self):
        r = self.client.post("/api/cameras", json.dumps({"project_id": str(self.project.pk), "name": "M",
                                                         "url": "rtsp://10.0.0.5/s1", "trigger": "motion"}),
                             content_type="application/json")
        self.assertEqual(r.status_code, 201, r.content)
        body = r.json()
        self.assertEqual((body["trigger"], body["model_id"], body["motion_still_s"]), ("motion", None, 10))
        r = self.client.patch(f"/api/cameras/{body['id']}", json.dumps({"motion_area_pct": 2.5}),
                              content_type="application/json")
        self.assertEqual(r.status_code, 200, r.content)
        self.assertEqual(r.json()["motion_area_pct"], 2.5)
        self.assertEqual(r.json()["model_id"], None)  # an update doesn't sneak the default model in

    def test_small_threshold_and_peak_in_status(self):
        from django.utils import timezone

        from cameras.services import set_motion_peak

        r = self.post(motion_area_pct="0.01")  # distant birds
        self.assertEqual(r.status_code, 302, r.content.decode()[:3000])
        cam = Camera.objects.get()
        url = reverse("cameras:status", args=[cam.pk])
        set_motion_peak(cam.pk, 0.034)
        self.assertIsNone(self.client.get(url).json()["motion_peak_pct"])  # not running: nothing to show
        Camera.objects.filter(pk=cam.pk).update(enabled=True, state=Camera.LIVE, last_seen=timezone.now())
        self.assertEqual(self.client.get(url).json()["motion_peak_pct"], 0.034)
        self.assertContains(self.client.get(reverse("cameras:detail", args=[cam.pk])), 'data-threshold="0.01"')

    def test_config_change_restarts(self):
        self.post()
        cam = Camera.objects.get()
        h = cam.config_hash()
        cam.motion_area_pct = 3
        self.assertNotEqual(cam.config_hash(), h)


def write_video(path: Path, seconds=8, fps=10, size=(160, 120), move=(2.0, 4.0)):
    """A still grey scene; between move[0] and move[1] s a white square slides across it."""
    import cv2
    import numpy as np

    w, h = size
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    for i in range(int(seconds * fps)):
        t = i / fps
        img = np.full((h, w, 3), 90, np.uint8)
        cv2.rectangle(img, (10, 80), (60, 110), (40, 120, 40), -1)  # some still scenery
        if move[0] <= t < move[1]:
            x = int(10 + (t - move[0]) / (move[1] - move[0]) * (w - 50))
            cv2.rectangle(img, (x, 20), (x + 30, 50), (255, 255, 255), -1)
        out.write(img)
    out.release()


@unittest.skipUnless(HAS_CV2, "worker-only test (needs OpenCV)")
class MotionWatchTests(SimpleTestCase):
    def test_boxes_warmup_and_scene_change(self):
        import numpy as np

        from vision.stream import MOTION_WARMUP, CameraConfig, MotionWatch

        watch = MotionWatch(CameraConfig(weights="", out_dir=Path(TMP), trigger="motion", sample_fps=5))
        still = np.full((120, 160, 3), 90, np.uint8)
        for _ in range(MOTION_WARMUP + 6):
            self.assertEqual(watch(still), [])
        moved = still.copy()
        moved[20:50, 60:90] = 255
        boxes = watch(moved)
        self.assertEqual(len(boxes), 1)
        x1, y1, x2, y2 = boxes[0]["bbox"]
        self.assertTrue(55 <= x1 <= 62 and 85 <= x2 <= 95 and 15 <= y1 <= 22 and 45 <= y2 <= 55, boxes[0]["bbox"])
        self.assertEqual(boxes[0]["class_name"], "motion")
        cut = np.full((120, 160, 3), 220, np.uint8)  # the whole picture changes: a cut, not movement
        self.assertEqual(watch(cut), [])
        self.assertEqual(watch.frames, 0)

    def test_peak_counts_movement_below_the_threshold(self):
        import numpy as np

        from vision.stream import MOTION_WARMUP, CameraConfig, MotionWatch

        # a 10x10 px speck in 160x120 = 0.52 %: below a 2 % threshold, so no alert, but the peak shows it
        watch = MotionWatch(CameraConfig(weights="", out_dir=Path(TMP), trigger="motion", motion_area_pct=2))
        still = np.full((120, 160, 3), 90, np.uint8)
        for _ in range(MOTION_WARMUP + 6):
            watch(still)
        self.assertEqual(watch.peak_pct(), 0.0)
        speck = still.copy()
        speck[50:60, 70:80] = 255
        self.assertEqual(watch(speck), [])
        self.assertGreater(watch.peak_pct(), 0.3)
        self.assertLess(watch.peak_pct(), 2)

    def test_small_movers_survive_at_full_resolution(self):
        import numpy as np

        from vision.stream import MOTION_WARMUP, CameraConfig, MotionWatch

        # a 10x6 px bird in a 1280x720 frame: the old 640 px measurement smoothed it away
        watch = MotionWatch(CameraConfig(weights="", out_dir=Path(TMP), trigger="motion", motion_area_pct=0.005))
        still = np.full((720, 1280, 3), 150, np.uint8)
        for _ in range(MOTION_WARMUP + 6):
            watch(still)
        bird = still.copy()
        bird[200:206, 600:610] = 40
        boxes = watch(bird)
        self.assertEqual(len(boxes), 1, watch.peak_pct())

    def test_zone(self):
        import numpy as np

        from vision.stream import MOTION_WARMUP, CameraConfig, MotionWatch

        watch = MotionWatch(CameraConfig(weights="", out_dir=Path(TMP), trigger="motion", zone=(0.5, 0, 1, 1)))
        still = np.full((120, 160, 3), 90, np.uint8)
        for _ in range(MOTION_WARMUP + 6):
            watch(still)
        left = still.copy()
        left[20:50, 10:40] = 255  # outside the zone
        self.assertEqual(watch(left), [])


@unittest.skipUnless(HAS_CV2, "worker-only test (needs OpenCV)")
@override_settings(MEDIA_ROOT=TMP, YOSINT_FIELD_KEY="test-key")
class MotionRunTests(TestCase):
    def test_moving_square_raises_a_motion_alert_without_a_model(self):
        from cameras.worker import run
        from vision.sources import FileSource

        user = get_user_model().objects.create_user("m", password="pw-123456!")
        project = Project.objects.create(owner=user, name="Run")
        cam = Camera.objects.create(project=project, name="Still", url="rtsp://cam/x", trigger=Camera.MOTION,
                                    model=None, sample_fps=5, min_hits=2, window=3, cooldown_s=0, motion_still_s=1,
                                    pre_s=1, post_s=1, enabled=True)
        video = Path(TMP) / "still.mp4"
        write_video(video)
        deadline = time.time() + 30

        def should_stop():
            ev = CameraEvent.objects.filter(camera=cam).first()
            return time.time() > deadline or (ev is not None and ev.clip_status != CameraEvent.RECORDING)

        started = time.time()
        run(str(cam.pk), should_stop, source=FileSource(video), device="cpu")
        events = list(CameraEvent.objects.filter(camera=cam))
        self.assertEqual(len(events), 1)
        ev = events[0]
        self.assertEqual(ev.class_names, ["motion"])
        self.assertEqual(ev.max_conf, 0.0)
        self.assertTrue(all(d["class_id"] == -1 for d in ev.detections))
        # the alert came from the square (starts at 2 s), not from the scene at start-up
        self.assertGreater(ev.started_at.timestamp() - started, 1.5)
        self.assertTrue((ev.output_dir / "annotated.jpg").is_file())
        self.assertEqual(ev.clip_status, CameraEvent.READY, ev.clip_error)
