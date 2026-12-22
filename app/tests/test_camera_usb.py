"""USB webcams (Linux hosts). No real devices here: the V4L2 query and the device list are faked.

    docker compose run --rm web python manage.py test tests.test_camera_usb
"""

import struct
import sys
from types import SimpleNamespace
from unittest import mock

from django.contrib.auth import get_user_model
from django.core.cache import cache
from django.test import SimpleTestCase, TestCase
from django.urls import reverse

from cameras.models import Camera
from cameras.services import USB_DEVICES_KEY, CameraRejected, publish_usb_devices, set_enabled
from cameras.supervisor import Supervisor
from mlmodels.models import MLModel
from projects.models import Project
from sitesettings.models import SiteSettings
from vision import usb
from vision.sources import UsbSource


def cap_struct(card=b"HD Webcam", caps=0x84200001, device_caps=0x04200001, driver=b"uvcvideo", bus=b"usb-0000:00:14.0-1"):
    return struct.pack("16s32s32sIII3I", driver, card, bus, 0x60000, caps, device_caps, 0, 0, 0)


class V4L2Tests(SimpleTestCase):
    def test_ioctl_number(self):
        self.assertEqual(usb.VIDIOC_QUERYCAP, 0x80685600)  # _IOR('V', 0, struct v4l2_capability), 104 bytes

    def test_parse_capability(self):
        cam = usb.parse_capability(cap_struct())
        self.assertEqual((cam["name"], cam["driver"], cam["capture"]), ("HD Webcam", "uvcvideo", True))
        meta = usb.parse_capability(cap_struct(device_caps=0x04A00000))  # the webcam's metadata node
        self.assertFalse(meta["capture"])
        old = usb.parse_capability(cap_struct(caps=0x00000001, device_caps=0))  # old driver: no per-node caps
        self.assertTrue(old["capture"])

    def test_device_paths(self):
        self.assertTrue(usb.is_device_path("/dev/video0"))
        self.assertTrue(usb.is_device_path("/dev/video12"))
        for bad in ("/dev/video", "/dev/sda", "/dev/video0/../sda", "/etc/passwd", "video0", "/dev/video1 "):
            self.assertFalse(usb.is_device_path(bad), bad)

    def test_list_devices(self):
        answers = {"/dev/video0": usb.parse_capability(cap_struct()),
                   "/dev/video1": usb.parse_capability(cap_struct(device_caps=0x04A00000)),  # metadata: hidden
                   "/dev/video2": None,                                                     # permission denied
                   "/dev/video10": usb.parse_capability(cap_struct(card=b"Capture card"))}
        with mock.patch("vision.usb.glob.glob", return_value=["/dev/video10", "/dev/video2", "/dev/video1",
                                                               "/dev/video0", "/dev/vfoo"]):
            devices = usb.list_devices(query_fn=answers.get)
        self.assertEqual([d["path"] for d in devices], ["/dev/video0", "/dev/video2", "/dev/video10"])
        self.assertEqual(devices[0]["name"], "HD Webcam")
        self.assertFalse(devices[1]["readable"])

    def test_source(self):
        with self.assertRaises(ValueError):
            UsbSource("/etc/passwd")
        src = UsbSource("/dev/video97")
        self.assertIn("setup.sh --usb", src.diagnose())  # not passed into the container
        self.assertFalse(src.paced)


class UsbCameraTests(TestCase):
    def setUp(self):
        User = get_user_model()
        self.admin = User.objects.create_user("admin", password="pw-123456!", is_staff=True)
        self.alice = User.objects.create_user("alice", password="pw-123456!")
        self.project = Project.objects.create(owner=self.alice, name="Office")
        self.model = MLModel.objects.create(name="COCO", bundled_name="yolo26n.pt", task="detect", status="ready",
                                            class_names={"0": "person"})
        s = SiteSettings.load()
        s.allow_cameras, s.allow_usb_cameras, s.max_cameras = True, True, 8
        s.save()
        cache.delete(USB_DEVICES_KEY)

    def tearDown(self):
        cache.delete(USB_DEVICES_KEY)

    def form(self, **kw):
        data = {"name": "Desk", "url": "/dev/video0", "model_id": str(self.model.pk), "classes": ["0"],
                "conf": "0.4", "imgsz": "640", "sample_fps": "2", "min_hits": "3", "window": "5", "cooldown_s": "60",
                "pre_s": "5", "post_s": "5"}
        data.update(kw)
        return data

    def create_as(self, user, **kw):
        self.client.force_login(user)
        return self.client.post(reverse("cameras:create", args=[self.project.pk]), self.form(**kw))

    def staff_project(self):
        p = Project.objects.create(owner=self.admin, name="Lab")
        self.project = p
        return p

    def test_staff_can_add_a_webcam(self):
        self.staff_project()
        r = self.create_as(self.admin, username="x", password="y")
        self.assertEqual(r.status_code, 302, r.content.decode()[:3000])
        cam = Camera.objects.get()
        self.assertEqual((cam.kind, cam.url, cam.username, cam.get_secrets()), (Camera.USB, "/dev/video0", "", {}))
        self.assertContains(self.client.get(reverse("cameras:detail", args=[cam.pk])), "USB webcam on the server")

    def test_editors_who_arent_staff_cant_add_or_repoint_one(self):
        r = self.create_as(self.alice)
        self.assertContains(r, "Only staff can connect a webcam")
        cam = Camera.objects.create(project=self.project, name="Desk", kind=Camera.USB, url="/dev/video0",
                                    model=self.model, classes=[0])
        edit = reverse("cameras:edit", args=[cam.pk])
        r = self.client.post(edit, self.form(conf="0.6"))  # tuning alerts on an existing webcam is fine
        self.assertEqual(r.status_code, 302, r.content.decode()[:3000])
        cam.refresh_from_db()
        self.assertEqual(cam.conf, 0.6)
        r = self.client.post(edit, self.form(url="/dev/video1"))  # pointing it at another device is not
        self.assertContains(r, "Only staff can connect a webcam")

    def test_needs_the_setting(self):
        self.staff_project()
        s = SiteSettings.load()
        s.allow_usb_cameras = False
        s.save()
        self.assertContains(self.create_as(self.admin), "Only staff can connect a webcam")
        cam = Camera.objects.create(project=self.project, name="Desk", kind=Camera.USB, url="/dev/video0",
                                    model=self.model)
        with self.assertRaisesRegex(CameraRejected, "USB cameras are turned off"):
            set_enabled(cam, True)

    def test_one_camera_per_device(self):
        a = Camera.objects.create(project=self.project, name="A", kind=Camera.USB, url="/dev/video0", model=self.model)
        b = Camera.objects.create(project=self.project, name="B", kind=Camera.USB, url="/dev/video0", model=self.model)
        c = Camera.objects.create(project=self.project, name="C", kind=Camera.USB, url="/dev/video2", model=self.model)
        set_enabled(a, True)
        with self.assertRaisesRegex(CameraRejected, "'A' is already using /dev/video0"):
            set_enabled(b, True)
        set_enabled(c, True)
        # the supervisor enforces it too (e.g. enabled through the admin)
        Camera.objects.filter(pk=b.pk).update(enabled=True)
        want = Supervisor(start_process=lambda cid: None).desired()
        self.assertEqual(set(want), {str(a.pk), str(c.pk)})
        b.refresh_from_db()
        self.assertEqual(b.state, Camera.ERROR)
        self.assertIn("already using /dev/video0", b.last_error)
        s = SiteSettings.load()
        s.allow_usb_cameras = False
        s.save()
        self.assertEqual(Supervisor(start_process=lambda cid: None).desired(), {})

    def test_connection_test_reports_what_the_streams_service_sees(self):
        self.staff_project()
        self.client.force_login(self.admin)
        url = reverse("cameras:test", args=[self.project.pk])
        r = self.client.post(url, {"url": "/dev/video0"}).json()
        self.assertFalse(r["ok"])
        self.assertIn("streams service isn't running", r["error"])
        publish_usb_devices([{"path": "/dev/video0", "name": "HD Webcam", "bus": "usb-1", "readable": True},
                             {"path": "/dev/video2", "name": "", "bus": "", "readable": False}])
        r = self.client.post(url, {"url": "/dev/video0"}).json()
        self.assertTrue(r["ok"])
        self.assertNotIn("image", r)
        self.assertIn("HD Webcam", r["message"])
        self.assertIn("permission denied", self.client.post(url, {"url": "/dev/video2"}).json()["error"])
        self.assertIn("can't see /dev/video5", self.client.post(url, {"url": "/dev/video5"}).json()["error"])

    def test_form_lists_webcams_for_staff_only(self):
        publish_usb_devices([{"path": "/dev/video0", "name": "HD Webcam", "bus": "usb-1", "readable": True}])
        self.client.force_login(self.alice)
        self.assertNotContains(self.client.get(reverse("cameras:create", args=[self.project.pk])), "data-usb-pick")
        self.staff_project()
        self.client.force_login(self.admin)
        r = self.client.get(reverse("cameras:create", args=[self.project.pk]))
        self.assertContains(r, 'data-usb-pick="/dev/video0"')
        self.assertContains(r, "HD Webcam")

    def test_worker_opens_the_device(self):
        from cameras import worker

        cam = Camera.objects.create(project=self.project, name="Desk", kind=Camera.USB, url="/dev/video0",
                                    model=self.model)
        seen = {}

        class CameraConfig:
            def __init__(self, **kw):
                self.__dict__.update(kw)

        fake = SimpleNamespace(LIVE="live", CameraConfig=CameraConfig, write_jpeg=None,
                               run_camera=lambda source, *a, **k: seen.setdefault("source", source))
        with mock.patch.dict(sys.modules, {"vision.stream": fake}):
            worker.run(str(cam.pk), lambda: True, model=object())
        self.assertIsInstance(seen["source"], UsbSource)
        self.assertEqual(seen["source"].path, "/dev/video0")
