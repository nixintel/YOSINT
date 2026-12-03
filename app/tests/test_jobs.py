import tempfile
from pathlib import Path
from unittest import mock

from django.contrib.auth import get_user_model
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import TestCase, override_settings
from django.urls import reverse
from pydantic import ValidationError

from assets.services import ingest_upload
from jobs.models import Job
from jobs.schemas import DetectParams, detect_defaults
from mlmodels.models import MLModel
from mlmodels.services import ModelRejected, ingest_model
from projects.models import Project, ProjectMember
from sitesettings.models import SiteSettings

from .helpers import jpeg_bytes, upload

TMP = tempfile.mkdtemp()


class DetectParamsTests(TestCase):
    def test_conf_rounded_to_two_decimals(self):
        self.assertEqual(DetectParams(conf=0.257).conf, 0.26)

    def test_conf_out_of_range_rejected(self):
        for bad in (-0.01, 1.01, 5):
            with self.assertRaises(ValidationError):
                DetectParams(conf=bad)

    def test_imgsz_snapped_to_multiple_of_32_and_capped(self):
        self.assertEqual(DetectParams(imgsz=650).imgsz, 640)
        self.assertEqual(DetectParams(imgsz=1280).imgsz, 1280)
        with self.assertRaises(ValidationError):
            DetectParams(imgsz=1281)
        with self.assertRaises(ValidationError):
            DetectParams(imgsz=100)

    def test_unknown_fields_rejected(self):
        with self.assertRaises(ValidationError):
            DetectParams(confidence=0.5)


@override_settings(MEDIA_ROOT=TMP, UPLOAD_TMP_DIR=Path(TMP) / "tmp")
@mock.patch("jobs.tasks.run_detect.delay", return_value=mock.Mock(id="celery-1"))
class DetectJobTests(TestCase):
    def setUp(self):
        User = get_user_model()
        self.alice = User.objects.create_user("alice", password="pw-123456!")
        self.bob = User.objects.create_user("bob", password="pw-123456!")
        self.model = MLModel.objects.create(name="COCO", bundled_name="yolo26n.pt", task="detect", status="ready",
                                            class_names={"0": "person", "2": "car"}, sha256="abc")
        self.project = Project.objects.create(owner=self.alice, name="P")
        self.asset = ingest_upload(self.project, upload("a.jpg", jpeg_bytes()), self.alice)
        self.url = reverse("jobs:detect-create", args=[self.asset.pk])

    def test_form_creates_job_with_frozen_params(self, delay):
        self.client.force_login(self.alice)
        r = self.client.post(self.url, {"model_id": self.model.pk, "conf": "0.456", "imgsz": "1000",
                                        "classes": ["0"], "vid_stride": "3", "track": "on"})
        job = Job.objects.get()
        self.assertRedirects(r, reverse("jobs:detail", args=[job.pk]), fetch_redirect_response=False)
        self.assertEqual(job.params["conf"], 0.46)
        self.assertEqual(job.params["imgsz"], 992)
        self.assertEqual(job.params["classes"], [0])
        self.assertEqual(job.model_snapshot["sha256"], "abc")
        delay.assert_called_once_with(str(job.pk))
        self.assertEqual(self.client.get(r.url).status_code, 200)

    def test_default_model_used_when_none_given(self, delay):
        self.client.force_login(self.alice)
        self.client.post(self.url, {"conf": "0.3", "imgsz": "640"})
        self.assertEqual(Job.objects.get().model, self.model)

    def test_invalid_class_rejected(self, delay):
        self.client.force_login(self.alice)
        self.client.post(self.url, {"conf": "0.3", "imgsz": "640", "classes": ["99"]})
        self.assertFalse(Job.objects.exists())

    def test_invalid_conf_rejected(self, delay):
        self.client.force_login(self.alice)
        self.client.post(self.url, {"conf": "1.5", "imgsz": "640"})
        self.assertFalse(Job.objects.exists())

    def test_viewer_cannot_run_and_outsider_cannot_see(self, delay):
        ProjectMember.objects.create(project=self.project, user=self.bob, role="viewer")
        self.client.force_login(self.bob)
        self.assertEqual(self.client.post(self.url, {"conf": "0.3"}).status_code, 403)
        ProjectMember.objects.all().delete()
        self.client.force_login(self.alice)
        self.client.post(self.url, {"conf": "0.3", "imgsz": "640"})
        job = Job.objects.get()
        self.client.force_login(self.bob)
        self.assertEqual(self.client.get(reverse("jobs:detail", args=[job.pk])).status_code, 404)
        self.assertEqual(self.client.get(f"/api/jobs/{job.pk}").status_code, 404)
        self.assertEqual(self.client.get(reverse("jobs:export", args=[job.pk, "csv"])).status_code, 404)

    def test_api_start_and_poll(self, delay):
        self.client.force_login(self.alice)
        r = self.client.post("/api/jobs/detect", {"asset_id": str(self.asset.pk), "params": {"conf": 0.5}},
                             content_type="application/json")
        self.assertEqual(r.status_code, 201, r.content)
        r = self.client.get(f"/api/jobs/{r.json()['id']}")
        self.assertEqual(r.json()["status"], "queued")

    def test_asset_page_shows_analyse_form(self, delay):
        self.client.force_login(self.alice)
        r = self.client.get(reverse("assets:detail", args=[self.asset.pk]))
        self.assertContains(r, "Run detection")
        self.assertContains(r, 'name="conf"')


@override_settings(MEDIA_ROOT=TMP)
class SettingsDefaultsTests(TestCase):
    def test_staff_can_save_detect_defaults(self):
        admin = get_user_model().objects.create_superuser("root", "r@example.com", "pw-123456!")
        self.client.force_login(admin)
        r = self.client.post(reverse("sitesettings:edit"),
                             {"section": "detect", "conf": "0.55", "imgsz": "1280", "vid_stride": "2", "track": "on"})
        self.assertEqual(r.status_code, 302)
        d = detect_defaults()
        self.assertEqual((d.conf, d.imgsz, d.vid_stride, d.track), (0.55, 1280, 2, True))
        self.assertEqual(self.client.get(reverse("sitesettings:edit")).status_code, 200)

    def test_bad_defaults_ignored(self):
        s = SiteSettings.load()
        s.job_defaults = {"detect": {"conf": 7}}
        s.save()
        self.assertEqual(detect_defaults().conf, 0.25)


@override_settings(MEDIA_ROOT=TMP)
class ModelUploadTests(TestCase):
    def setUp(self):
        self.admin = get_user_model().objects.create_superuser("root", "r@example.com", "pw-123456!")
        self.user = get_user_model().objects.create_user("u", password="pw-123456!")

    def test_rejects_wrong_extension_and_non_zip(self):
        with self.assertRaises(ModelRejected):
            ingest_model(SimpleUploadedFile("m.onnx", b"PK\x03\x04xx"), self.admin)
        with self.assertRaises(ModelRejected):
            ingest_model(SimpleUploadedFile("m.pt", b"not a zip"), self.admin)
        self.assertFalse(MLModel.objects.exists())

    @mock.patch("mlmodels.tasks.validate_upload.delay")
    def test_accepts_zip_pt_and_queues_validation(self, delay):
        m = ingest_model(SimpleUploadedFile("mine.pt", b"PK\x03\x04" + b"\x00" * 100), self.admin)
        self.assertEqual((m.status, m.scope, m.name), ("pending", "global", "mine"))
        delay.assert_called_once_with(str(m.pk))

    def test_non_staff_blocked_unless_enabled(self):
        self.client.force_login(self.user)
        up = SimpleUploadedFile("mine.pt", b"PK\x03\x04" + b"\x00" * 10)
        self.assertEqual(self.client.post(reverse("mlmodels:list"), {"file": up}).status_code, 403)
        self.assertEqual(self.client.get(reverse("mlmodels:list")).status_code, 200)
