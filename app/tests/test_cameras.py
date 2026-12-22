"""Live cameras: URL and secret handling, alert rules, the supervisor, permissions, and (worker image) a full
run on a looping video file.

    docker compose run --rm web python manage.py test tests.test_cameras      # everything but the video run
    docker compose run --rm worker python manage.py test tests.test_cameras   # including it
"""

import importlib.util
import json
import tempfile
import time
from datetime import timedelta
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from django.contrib.auth import get_user_model
from django.test import SimpleTestCase, TestCase, override_settings
from django.urls import reverse
from django.utils import timezone

from cameras.models import Camera, CameraEvent
from mlmodels.models import MLModel
from projects.models import Project, ProjectMember
from sitesettings.models import SiteSettings
from vision.alerting import AlertTrigger, in_zone
from vision.probe import (AUTH, REFUSED, UrlError, check_url, classify, headers_blob, parse_headers, redact,
                          split_credentials, with_credentials)

HAS_CV2 = importlib.util.find_spec("cv2") is not None
TMP = tempfile.mkdtemp()


def det(cls=0, conf=0.9, bbox=(10, 10, 50, 50), track=None, name="person"):
    return {"class_id": cls, "class_name": name, "conf": conf, "bbox": list(bbox), "track_id": track}


# --- URLs, credentials, errors -----------------------------------------------------------------------------

class UrlHelperTests(SimpleTestCase):
    def test_credentials_are_split_out_of_the_url(self):
        clean, user, pw = split_credentials("rtsp://admin:p%40ss:w0rd@192.168.1.20:554/Streaming/101")
        self.assertEqual(clean, "rtsp://192.168.1.20:554/Streaming/101")
        self.assertEqual((user, pw), ("admin", "p@ss:w0rd"))
        self.assertEqual(split_credentials("rtsp://cam/x"), ("rtsp://cam/x", "", ""))

    def test_connect_url_quotes_special_characters(self):
        url = with_credentials("rtsp://cam:554/live", "ad min", "p@ss/w:rd#1", "token=abc")
        self.assertEqual(url, "rtsp://ad%20min:p%40ss%2Fw%3Ard%231@cam:554/live?token=abc")
        # round trip
        self.assertEqual(split_credentials(url)[1:], ("ad min", "p@ss/w:rd#1"))
        self.assertEqual(with_credentials("http://cam/v.mjpg?res=hi", query="?key=1"), "http://cam/v.mjpg?res=hi&key=1")

    def test_allowed_and_rejected_urls(self):
        self.assertEqual(check_url(" RTSP://192.168.1.20/s1 "), "rtsp://192.168.1.20/s1")
        self.assertEqual(check_url("https://cam.example.org"), "https://cam.example.org/")
        for bad in ("file:///etc/passwd", "concat:a|b", "ftp://x/y", "rtsp://", "rtsp://127.0.0.1/x",
                    "http://localhost:8000/admin", "http://169.254.169.254/latest/meta-data", "http://[::1]/x",
                    "http://0.0.0.0/", "rtsp://cam:99999/x", "rtsp://cam/a b", ""):
            with self.assertRaises(UrlError, msg=bad):
                check_url(bad)

    def test_redact_removes_logins_and_tokens(self):
        msg = ("Could not open rtsp://admin:hunter22@10.0.0.5/live and http://x/cam?user=a&token=s3cr3t&res=1 "
               "with key hunter22")
        out = redact(msg, secrets=["hunter22"])
        self.assertNotIn("hunter22", out)
        self.assertNotIn("s3cr3t", out)
        self.assertIn("rtsp://***@10.0.0.5/live", out)
        self.assertIn("res=1", out)

    def test_ffmpeg_errors_become_readable(self):
        self.assertEqual(classify("[rtsp @ 0x5] method DESCRIBE failed: 401 Unauthorized")[0], AUTH)
        self.assertEqual(classify("[http @ 0x1] HTTP error 403 Forbidden")[0], AUTH)
        self.assertEqual(classify("rtsp://cam: Connection refused")[0], REFUSED)
        self.assertIn("404", classify("Server returned 404 Not Found")[1])
        self.assertTrue(classify("")[1])

    def test_headers(self):
        self.assertEqual(parse_headers("Authorization: Bearer abc\n\nCookie: a=1; b=2"),
                         [("Authorization", "Bearer abc"), ("Cookie", "a=1; b=2")])
        self.assertEqual(headers_blob("X-Key: 1"), "X-Key: 1\r\n")
        for bad in ("no colon here", "Bad Name: x", "Empty:"):
            with self.assertRaises(UrlError):
                parse_headers(bad)


class SecretTests(SimpleTestCase):
    def test_round_trip_and_key_change(self):
        from core.crypto import SecretError, decrypt, encrypt

        with override_settings(YOSINT_FIELD_KEY="key-one"):
            token = encrypt({"password": "hunter22", "query": ""})
            self.assertNotIn("hunter22", token)
            self.assertEqual(decrypt(token), {"password": "hunter22"})  # empty values aren't stored
            self.assertEqual(encrypt({}), "")
            self.assertEqual(decrypt(""), {})
        with override_settings(YOSINT_FIELD_KEY="key-two"), self.assertRaises(SecretError):
            decrypt(token)


# --- Alert rules -------------------------------------------------------------------------------------------

class AlertTriggerTests(SimpleTestCase):
    SIZE = (100, 100)

    def test_debounce_needs_min_hits_in_window(self):
        trig = AlertTrigger(classes=[0], min_hits=3, window=5, cooldown_s=0)
        seq = [[det()], [], [det()], [], [det()]]
        fired = [trig.feed(i, d, self.SIZE) for i, d in enumerate(seq)]
        self.assertEqual([bool(f) for f in fired], [False, False, False, False, True])

    def test_one_frame_fluke_never_fires(self):
        trig = AlertTrigger(classes=[0], min_hits=2, window=5, cooldown_s=0)
        self.assertIsNone(trig.feed(0, [det()], self.SIZE))
        for t in range(1, 10):
            self.assertIsNone(trig.feed(t, [], self.SIZE))

    def test_other_classes_ignored_and_empty_means_any(self):
        trig = AlertTrigger(classes=[2], min_hits=1, window=1)
        self.assertIsNone(trig.feed(0, [det(cls=0)], self.SIZE))
        self.assertTrue(trig.feed(1, [det(cls=2, name="car")], self.SIZE))
        self.assertTrue(AlertTrigger(classes=[], min_hits=1, window=1).feed(0, [det(cls=7)], self.SIZE))

    def test_cooldown(self):
        trig = AlertTrigger(classes=[0], min_hits=1, window=1, cooldown_s=60)
        self.assertTrue(trig.feed(0, [det()], self.SIZE))
        self.assertIsNone(trig.feed(30, [det()], self.SIZE))
        self.assertTrue(trig.feed(61, [det()], self.SIZE))

    def test_same_track_alerts_once(self):
        trig = AlertTrigger(classes=[0], min_hits=1, window=1, cooldown_s=10)
        self.assertTrue(trig.feed(0, [det(track=5)], self.SIZE))
        self.assertIsNone(trig.feed(100, [det(track=5)], self.SIZE))  # still the same person
        hit = trig.feed(101, [det(track=5), det(track=6)], self.SIZE)  # someone new joins
        self.assertEqual({d["track_id"] for d in hit}, {5, 6})

    def test_zone_uses_box_centre(self):
        zone = (0.5, 0.0, 1.0, 1.0)  # right half
        self.assertFalse(in_zone(det(bbox=(0, 0, 40, 40)), zone, self.SIZE))
        self.assertTrue(in_zone(det(bbox=(40, 0, 100, 40)), zone, self.SIZE))  # centre x = 70
        trig = AlertTrigger(classes=[0], min_hits=1, window=1, zone=zone)
        self.assertIsNone(trig.feed(0, [det(bbox=(0, 0, 40, 40))], self.SIZE))
        self.assertTrue(trig.feed(1, [det(bbox=(60, 0, 90, 40))], self.SIZE))
        self.assertIsNone(AlertTrigger(zone=(0, 0, 1, 1)).zone)  # the whole frame means no zone


# --- Django: forms, views, API, permissions ----------------------------------------------------------------

@override_settings(MEDIA_ROOT=TMP, YOSINT_FIELD_KEY="test-key")
class CameraWebTests(TestCase):
    def setUp(self):
        User = get_user_model()
        self.alice = User.objects.create_user("alice", password="pw-123456!")
        self.bob = User.objects.create_user("bob", password="pw-123456!")
        self.project = Project.objects.create(owner=self.alice, name="Gate")
        self.model = MLModel.objects.create(name="COCO", bundled_name="yolo26n.pt", task="detect", status="ready",
                                            class_names={"0": "person", "2": "car"})
        s = SiteSettings.load()
        s.allow_cameras = True
        s.save()
        self.client.force_login(self.alice)

    def form(self, **kw):
        data = {"name": "Front gate", "url": "rtsp://admin:hunter22@192.168.1.20:554/s1", "model_id": str(self.model.pk),
                "classes": ["0"], "conf": "0.5", "imgsz": "640", "sample_fps": "2", "min_hits": "3", "window": "5",
                "cooldown_s": "60", "pre_s": "5", "post_s": "5", "zone_left": "0", "zone_top": "0",
                "zone_right": "1", "zone_bottom": "1"}
        data.update(kw)
        return data

    def make(self, **kw) -> Camera:
        r = self.client.post(reverse("cameras:create", args=[self.project.pk]), self.form(**kw))
        self.assertEqual(r.status_code, 302, r.content.decode()[:2000])
        return Camera.objects.latest("created_at")

    def test_create_moves_login_out_of_the_url_and_encrypts_it(self):
        cam = self.make()
        self.assertEqual(cam.url, "rtsp://192.168.1.20:554/s1")
        self.assertEqual(cam.username, "admin")
        self.assertNotIn("hunter22", cam.secrets)
        self.assertEqual(cam.get_secrets(), {"password": "hunter22"})
        self.assertEqual(cam.connect_url(), "rtsp://admin:hunter22@192.168.1.20:554/s1")
        self.assertEqual(cam.classes, [0])
        self.assertIsNone(cam.zone)
        self.assertFalse(cam.enabled)
        # the password never comes back out
        for url in (reverse("cameras:detail", args=[cam.pk]), reverse("cameras:edit", args=[cam.pk]),
                    reverse("projects:detail", args=[self.project.pk]), f"/api/cameras/{cam.pk}", "/api/cameras"):
            body = self.client.get(url).content.decode()
            self.assertNotIn("hunter22", body, url)
        api = self.client.get(f"/api/cameras/{cam.pk}").json()
        self.assertTrue(api["has_password"])
        self.assertNotIn("secrets", api)

    def test_blank_password_keeps_saved_one_and_clear_forgets_it(self):
        cam = self.make()
        r = self.client.post(reverse("cameras:edit", args=[cam.pk]),
                             self.form(url="rtsp://192.168.1.20:554/s2", username="admin", password=""))
        self.assertEqual(r.status_code, 302)
        cam.refresh_from_db()
        self.assertEqual((cam.url, cam.get_secrets()), ("rtsp://192.168.1.20:554/s2", {"password": "hunter22"}))
        self.client.post(reverse("cameras:edit", args=[cam.pk]),
                         self.form(url="rtsp://192.168.1.20:554/s2", clear_secrets="on"))
        cam.refresh_from_db()
        self.assertEqual(cam.get_secrets(), {})

    def test_bad_urls_classes_and_zone_rejected(self):
        url = reverse("cameras:create", args=[self.project.pk])
        for kw in ({"url": "file:///etc/passwd"}, {"url": "http://169.254.169.254/"}, {"classes": ["99"]},
                   {"zone_left": "0.6", "zone_right": "0.5"}, {"min_hits": "6", "window": "5"},
                   {"headers": "not a header"}):
            r = self.client.post(url, self.form(**kw))
            self.assertEqual(r.status_code, 200, kw)  # form shown again with the error
        self.assertFalse(Camera.objects.exists())

    def test_zone_saved(self):
        cam = self.make(zone_left="0.25", zone_top="0.1", zone_right="0.75", zone_bottom="0.9")
        self.assertEqual(cam.zone, [0.25, 0.1, 0.75, 0.9])

    def test_cameras_off_by_default_on_the_server(self):
        s = SiteSettings.load()
        s.allow_cameras = False
        s.save()
        r = self.client.post(reverse("cameras:create", args=[self.project.pk]), self.form())
        self.assertEqual(r.status_code, 302)
        self.assertFalse(Camera.objects.exists())
        r = self.client.post("/api/cameras", json.dumps({"project_id": str(self.project.pk), "name": "x",
                                                         "url": "rtsp://cam/x"}), content_type="application/json")
        self.assertEqual(r.status_code, 403)

    def test_project_page_shows_cameras_section(self):
        page = reverse("projects:detail", args=[self.project.pk])
        add = reverse("cameras:create", args=[self.project.pk])
        self.assertContains(self.client.get(page), add)
        s = SiteSettings.load()
        s.allow_cameras = False
        s.save()
        r = self.client.get(page)  # owner but not staff: nothing to do here, so no section
        self.assertNotContains(r, 'id="cameras"')
        self.alice.is_staff = True
        self.alice.save()
        r = self.client.get(page)  # staff: section with a link to where cameras are switched on
        self.assertContains(r, 'id="cameras"')
        self.assertContains(r, reverse("sitesettings:edit"))
        self.assertNotContains(r, add)

    def test_enable_respects_server_limit(self):
        s = SiteSettings.load()
        s.max_cameras = 1
        s.save()
        a, b = self.make(name="A"), self.make(name="B")
        self.client.post(reverse("cameras:toggle", args=[a.pk]), {"enabled": "1"})
        self.client.post(reverse("cameras:toggle", args=[b.pk]), {"enabled": "1"})
        a.refresh_from_db(), b.refresh_from_db()
        self.assertTrue(a.enabled)
        self.assertFalse(b.enabled)
        self.client.post(reverse("cameras:toggle", args=[a.pk]), {"enabled": "0"})
        a.refresh_from_db()
        self.assertEqual((a.enabled, a.state), (False, Camera.STOPPED))

    def test_permissions(self):
        cam = self.make()
        ev = CameraEvent.objects.create(camera=cam, project=self.project, started_at=timezone.now(),
                                        class_names=["person"], snapshot="snapshot.jpg", annotated="annotated.jpg")
        ev.output_dir.mkdir(parents=True, exist_ok=True)
        (ev.output_dir / "snapshot.jpg").write_bytes(b"\xff\xd8jpeg")
        self.client.force_login(self.bob)
        for url in (reverse("cameras:detail", args=[cam.pk]), reverse("cameras:preview", args=[cam.pk]),
                    reverse("cameras:status", args=[cam.pk]), reverse("cameras:event", args=[ev.pk]),
                    reverse("cameras:event-file", args=[ev.pk, "snapshot.jpg"]),
                    reverse("cameras:alerts", args=[self.project.pk]), f"/api/cameras/{cam.pk}",
                    f"/api/camera-alerts/{ev.pk}"):
            self.assertEqual(self.client.get(url).status_code, 404, url)
        self.assertEqual(self.client.get("/api/camera-alerts/unseen").json()["count"], 0)
        self.assertEqual(self.client.get("/api/cameras").json(), [])

        ProjectMember.objects.create(project=self.project, user=self.bob, role="viewer")
        self.assertEqual(self.client.get(reverse("cameras:detail", args=[cam.pk])).status_code, 200)
        self.assertEqual(self.client.get(reverse("cameras:event-file", args=[ev.pk, "snapshot.jpg"])).status_code, 200)
        self.assertEqual(self.client.get(reverse("cameras:event-file", args=[ev.pk, "clip.mp4"])).status_code, 404)
        self.assertEqual(self.client.get("/api/camera-alerts/unseen").json()["count"], 1)
        for url, data in ((reverse("cameras:create", args=[self.project.pk]), self.form()),
                          (reverse("cameras:edit", args=[cam.pk]), self.form()),
                          (reverse("cameras:toggle", args=[cam.pk]), {"enabled": "1"}),
                          (reverse("cameras:delete", args=[cam.pk]), {}),
                          (reverse("cameras:event-ack", args=[ev.pk]), {}),
                          (reverse("cameras:test", args=[self.project.pk]), {"url": "rtsp://cam/x"})):
            self.assertEqual(self.client.post(url, data).status_code, 403, url)
        self.assertTrue(Camera.objects.filter(pk=cam.pk, enabled=False).exists())

    def test_alerts_seen_tags_and_notes(self):
        cam = self.make()
        ev = CameraEvent.objects.create(camera=cam, project=self.project, started_at=timezone.now(),
                                        class_names=["person"], snapshot="snapshot.jpg", annotated="annotated.jpg")
        self.assertEqual(self.client.get("/api/camera-alerts/unseen").json()["count"], 1)
        self.assertEqual(self.client.get(reverse("cameras:alerts-all")).status_code, 200)
        r = self.client.post(reverse("projects:tags-apply", args=[self.project.pk]),
                             {"kind": "event", "id": str(ev.pk), "add": "intruder"})
        self.assertEqual(r.status_code, 302)
        self.assertEqual(list(ev.tags.values_list("name", flat=True)), ["intruder"])
        self.client.post(reverse("projects:notes", args=[self.project.pk]),
                         {"kind": "event", "id": str(ev.pk), "notes": "Red jacket"})
        self.client.post(reverse("cameras:event-ack", args=[ev.pk]))
        ev.refresh_from_db()
        self.assertEqual((ev.notes, ev.acknowledged_by), ("Red jacket", self.alice))
        self.assertEqual(self.client.get("/api/camera-alerts/unseen").json()["count"], 0)

    def test_connection_test_uses_saved_secrets_when_left_blank(self):
        from vision.probe import ProbeResult

        cam = self.make()
        with mock.patch("cameras.views.test_connection", return_value=ProbeResult(True, jpeg=b"\xff\xd8x")) as tc:
            r = self.client.post(reverse("cameras:test", args=[self.project.pk]),
                                 {"url": cam.url, "username": "admin", "camera_id": str(cam.pk)})
        self.assertTrue(r.json()["ok"])
        self.assertTrue(r.json()["image"].startswith("data:image/jpeg;base64,"))
        self.assertEqual(tc.call_args.args[:3], ("rtsp://192.168.1.20:554/s1", "admin", "hunter22"))
        r = self.client.post(reverse("cameras:test", args=[self.project.pk]), {"url": "file:///etc/passwd"})
        self.assertFalse(r.json()["ok"])

    def test_api_create_and_update(self):
        r = self.client.post("/api/cameras", json.dumps({
            "project_id": str(self.project.pk), "name": "Dock", "url": "rtsp://u:pw123@10.1.1.1/live",
            "classes": [0, 2], "zone": [0, 0, 0.5, 1]}), content_type="application/json")
        self.assertEqual(r.status_code, 201, r.content)
        body = r.json()
        self.assertEqual((body["url"], body["username"], body["has_password"]), ("rtsp://10.1.1.1/live", "u", True))
        self.assertEqual(body["classes"], [0, 2])
        r = self.client.patch(f"/api/cameras/{body['id']}", json.dumps({"conf": 0.7, "zone": None}),
                              content_type="application/json")
        self.assertEqual(r.status_code, 200, r.content)
        self.assertEqual((r.json()["conf"], r.json()["zone"], r.json()["has_password"]), (0.7, None, True))
        r = self.client.patch(f"/api/cameras/{body['id']}", json.dumps({"url": "file:///etc/passwd"}),
                              content_type="application/json")
        self.assertEqual(r.status_code, 400)

    def test_deleting_removes_files(self):
        cam = self.make()
        ev = CameraEvent.objects.create(camera=cam, project=self.project, started_at=timezone.now())
        ev.output_dir.mkdir(parents=True)
        cam.delete()
        self.assertFalse(cam.output_dir.exists())

    def test_retention(self):
        from cameras.services import purge_old_events

        cam = self.make()
        old = CameraEvent.objects.create(camera=cam, project=self.project,
                                         started_at=timezone.now() - timedelta(days=40))
        new = CameraEvent.objects.create(camera=cam, project=self.project, started_at=timezone.now())
        self.assertEqual(purge_old_events(), 1)  # default: 30 days
        self.assertEqual(list(CameraEvent.objects.values_list("pk", flat=True)), [new.pk])
        self.assertFalse(CameraEvent.objects.filter(pk=old.pk).exists())


# --- Supervisor --------------------------------------------------------------------------------------------

class FakeProc:
    def __init__(self, cid):
        self.cid, self.alive, self.exitcode, self.terminated = cid, True, None, False

    def is_alive(self):
        return self.alive

    def terminate(self):
        self.terminated, self.alive, self.exitcode = True, False, -15

    def join(self, timeout=None):
        pass

    def kill(self):
        self.alive = False


@override_settings(YOSINT_FIELD_KEY="test-key")
class SupervisorTests(TestCase):
    def setUp(self):
        from cameras.supervisor import Supervisor

        user = get_user_model().objects.create_user("s", password="pw-123456!")
        self.project = Project.objects.create(owner=user, name="P")
        self.model = MLModel.objects.create(name="COCO", bundled_name="yolo26n.pt", task="detect", status="ready",
                                            class_names={"0": "person"})
        s = SiteSettings.load()
        s.allow_cameras, s.max_cameras = True, 2
        s.save()
        self.now = 1000.0
        self.started = []

        def start(cid):
            p = FakeProc(cid)
            self.started.append(p)
            return p

        self.sup = Supervisor(start_process=start, clock=lambda: self.now)

    def cam(self, name, enabled=True):
        return Camera.objects.create(project=self.project, name=name, url="rtsp://cam/x", model=self.model,
                                     enabled=enabled)

    def test_starts_stops_and_restarts_on_change(self):
        a, b = self.cam("a"), self.cam("b", enabled=False)
        self.sup.reconcile()
        self.assertEqual([p.cid for p in self.started], [str(a.pk)])
        self.sup.reconcile()
        self.assertEqual(len(self.started), 1)  # nothing changed

        Camera.objects.filter(pk=a.pk).update(conf=0.8)  # settings changed: restart
        self.sup.reconcile()
        self.assertTrue(self.started[0].terminated)
        self.assertEqual(len(self.started), 2)

        Camera.objects.filter(pk=a.pk).update(enabled=False)
        Camera.objects.filter(pk=b.pk).update(enabled=True)
        self.sup.reconcile()
        self.assertTrue(self.started[1].terminated)
        self.assertEqual(self.started[2].cid, str(b.pk))
        self.assertEqual(Camera.objects.get(pk=a.pk).state, Camera.STOPPED)

    def test_crash_backs_off(self):
        a = self.cam("a")
        self.sup.reconcile()
        self.started[0].alive, self.started[0].exitcode = False, 1
        self.sup.reconcile()  # notices the crash; waits 5 s before restarting
        a.refresh_from_db()
        self.assertEqual(a.state, Camera.ERROR)
        self.assertIn("exit code 1", a.last_error)
        self.assertEqual(len(self.started), 1)
        self.now += 6
        self.sup.reconcile()
        self.assertEqual(len(self.started), 2)
        self.started[1].alive = False
        self.sup.reconcile()
        self.now += 6  # second crash: 10 s
        self.sup.reconcile()
        self.assertEqual(len(self.started), 2)
        self.now += 5
        self.sup.reconcile()
        self.assertEqual(len(self.started), 3)

    def test_server_limit_and_master_switch(self):
        cams = [self.cam(n) for n in "abc"]
        self.sup.reconcile()
        self.assertEqual(len(self.started), 2)
        over = Camera.objects.get(pk=cams[2].pk)
        self.assertEqual(over.state, Camera.ERROR)
        self.assertIn("at most 2", over.last_error)
        s = SiteSettings.load()
        s.allow_cameras = False
        s.save()
        self.sup.reconcile()
        self.assertTrue(all(p.terminated for p in self.started))
        self.assertEqual(self.sup.running, {})


# --- A real run on a looping video (worker image) ----------------------------------------------------------

class _T:
    def __init__(self, a):
        import numpy as np

        self.a = np.array(a)

    def cpu(self):
        return self

    def numpy(self):
        return self.a


class _Boxes:
    """Just enough of ultralytics' Boxes for vision.detect._parse."""

    def __init__(self):
        self.xyxy, self.cls = _T([[20.0, 20.0, 80.0, 100.0]]), _T([0])
        self.conf, self.id = _T([0.91]), _T([1])

    def __len__(self):
        return 1


class FakeYOLO:
    """Sees one person (track 1) in every frame, so the run is deterministic without real weights."""

    names = {0: "person"}

    def __init__(self):
        self.calls = 0

    def track(self, frame, **kw):
        self.calls += 1
        return [SimpleNamespace(boxes=_Boxes())]


@unittest.skipUnless(HAS_CV2, "worker-only test (needs OpenCV)")
@override_settings(MEDIA_ROOT=TMP, YOSINT_FIELD_KEY="test-key")
class CameraRunTests(TestCase):
    def test_file_stream_raises_one_alert_with_snapshot_and_clip(self):
        from cameras.worker import run
        from vision.sources import FileSource

        from .helpers import mp4_bytes

        user = get_user_model().objects.create_user("r", password="pw-123456!")
        project = Project.objects.create(owner=user, name="Run")
        model = MLModel.objects.create(name="COCO", bundled_name="yolo26n.pt", task="detect", status="ready",
                                       class_names={"0": "person"})
        cam = Camera.objects.create(project=project, name="Loop", url="rtsp://cam/x", model=model, classes=[0],
                                    sample_fps=5, min_hits=2, window=3, cooldown_s=0, pre_s=1, post_s=1, enabled=True)
        video = Path(TMP) / "loop.mp4"
        video.write_bytes(mp4_bytes(seconds=2, size="160x120", rate=10))

        deadline = time.time() + 30

        def should_stop():
            ev = CameraEvent.objects.filter(camera=cam).first()
            return time.time() > deadline or (ev is not None and ev.clip_status != CameraEvent.RECORDING)

        fake = FakeYOLO()
        run(str(cam.pk), should_stop, source=FileSource(video), model=fake, device="cpu")

        events = list(CameraEvent.objects.filter(camera=cam))
        self.assertEqual(len(events), 1, "the same tracked person must alert once")
        ev = events[0]
        self.assertEqual(ev.class_names, ["person"])
        self.assertEqual(ev.detections[0]["track_id"], 1)
        self.assertEqual((ev.frame_width, ev.frame_height), (160, 120))
        self.assertTrue((ev.output_dir / "snapshot.jpg").is_file())
        self.assertTrue((ev.output_dir / "annotated.jpg").is_file())
        self.assertEqual(ev.clip_status, CameraEvent.READY, ev.clip_error)
        self.assertGreater((ev.output_dir / "clip.mp4").stat().st_size, 1000)
        self.assertTrue(cam.preview_path.is_file())
        cam.refresh_from_db()
        self.assertEqual(cam.state, Camera.STOPPED)
        self.assertGreaterEqual(fake.calls, 2)
