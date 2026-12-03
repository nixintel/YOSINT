import io
import tempfile
import zipfile
from pathlib import Path
from unittest import mock

import numpy as np
from django.contrib.auth import get_user_model
from django.test import SimpleTestCase, TestCase, override_settings
from django.urls import reverse
from pydantic import ValidationError

from assets.services import ingest_upload
from jobs.models import Crop, CropGroup, Job, Keyframe
from jobs.schemas import KeyframeParams, keyframe_defaults
from mlmodels.models import MLModel
from projects.models import Project, ProjectMember
from vision.similarity import group

from .helpers import jpeg_bytes, mp4_bytes, upload

TMP = tempfile.mkdtemp()


class KeyframeParamsTests(SimpleTestCase):
    def test_defaults_match_the_spec(self):
        p = KeyframeParams()
        self.assertEqual((p.conf, p.cooldown_s, p.check_every_n, p.use_motion, p.save_crops, p.similarity_threshold),
                         (0.5, 3.0, 2, True, False, 0.55))
        self.assertEqual(p.zone, (0.0, 0.0, 1.0, 1.0))

    def test_zone_rounded_and_validated(self):
        p = KeyframeParams(zone_left=0.12345, zone_right=0.9)
        self.assertEqual(p.zone_left, 0.123)
        with self.assertRaises(ValidationError):
            KeyframeParams(zone_left=0.6, zone_right=0.5)
        with self.assertRaises(ValidationError):
            KeyframeParams(zone_top=0.5, zone_bottom=0.505)
        with self.assertRaises(ValidationError):
            KeyframeParams(zone_right=1.2)

    def test_two_decimal_fields(self):
        p = KeyframeParams(conf=0.555, similarity_threshold=0.123)
        self.assertEqual((p.conf, p.similarity_threshold), (0.56, 0.12))


class SimilarityGroupingTests(SimpleTestCase):
    def test_centering_separates_clusters_that_raw_cosine_cannot(self):
        rng = np.random.default_rng(0)
        common = rng.normal(size=64) * 10           # the shared component that makes raw cosines ~0.9
        a, b = rng.normal(size=64), rng.normal(size=64)
        emb = np.stack([common + a + rng.normal(scale=.1, size=64) for _ in range(5)] +
                       [common + b + rng.normal(scale=.1, size=64) for _ in range(4)])
        raw = emb / np.linalg.norm(emb, axis=1, keepdims=True)
        self.assertGreater(float(raw[0] @ raw[8]), 0.9, "precondition: raw embeddings all look alike")
        labels = group(emb, ["car"] * 9, threshold=0.55)
        self.assertEqual(len(set(labels[:5])), 1)
        self.assertEqual(len(set(labels[5:])), 1)
        self.assertNotEqual(labels[0], labels[5])
        self.assertEqual(labels[0], 0, "largest group is numbered first")

    def test_never_groups_across_classes(self):
        # The first four crops look identical, but two are "car" and two "person": they must not mix.
        a, b = np.eye(8)[0] * 5 + 1, np.eye(8)[1] * 5 + 1
        emb = np.stack([a, a, a, a, b, b])
        labels = group(emb, ["car", "car", "person", "person", "dog", "dog"], threshold=0.5)
        self.assertEqual(len(set(labels)), 3)
        self.assertEqual(labels[0], labels[1])
        self.assertEqual(labels[2], labels[3])
        self.assertNotEqual(labels[0], labels[2])


@override_settings(MEDIA_ROOT=TMP, UPLOAD_TMP_DIR=Path(TMP) / "tmp")
@mock.patch("jobs.tasks.run_keyframes.delay", return_value=mock.Mock(id="celery-k"))
class KeyframeJobTests(TestCase):
    def setUp(self):
        User = get_user_model()
        self.alice = User.objects.create_user("alice", password="pw-123456!")
        self.bob = User.objects.create_user("bob", password="pw-123456!")
        MLModel.objects.create(name="COCO", bundled_name="yolo26n.pt", task="detect", status="ready",
                               class_names={"0": "person", "2": "car"})
        self.project = Project.objects.create(owner=self.alice, name="P")
        self.video = ingest_upload(self.project, upload("v.mp4", mp4_bytes(seconds=2)), self.alice)
        self.image = ingest_upload(self.project, upload("i.jpg", jpeg_bytes()), self.alice)

    def post(self, asset, **data):
        base = {"conf": "0.5", "imgsz": "640", "zone_left": "0.1", "zone_top": "0.2", "zone_right": "0.6",
                "zone_bottom": "0.9", "use_motion": "on", "motion_method": "mog2", "min_motion_area": "800",
                "check_every_n": "3", "cooldown_s": "2.5", "max_keyframes": "100", "dedupe_hamming": "4",
                "save_annotated": "on", "crop_padding": "0.1", "similarity_threshold": "0.6"}
        base.update(data)
        return self.client.post(reverse("jobs:keyframes-create", args=[asset.pk]), base)

    def test_form_creates_job(self, delay):
        self.client.force_login(self.alice)
        r = self.post(self.video, classes=["2"], group_similar="on")
        job = Job.objects.get()
        self.assertRedirects(r, reverse("jobs:detail", args=[job.pk]), fetch_redirect_response=False)
        self.assertEqual(job.type, "keyframes")
        p = job.params
        self.assertEqual((p["zone_left"], p["zone_bottom"], p["check_every_n"], p["cooldown_s"]), (0.1, 0.9, 3, 2.5))
        self.assertEqual((p["use_motion"], p["save_crops"], p["group_similar"], p["classes"]), (True, False, True, [2]))
        delay.assert_called_once_with(str(job.pk))
        self.assertEqual(self.client.get(r.url).status_code, 200)

    def test_bad_zone_rejected(self, delay):
        self.client.force_login(self.alice)
        self.post(self.video, zone_left="0.7", zone_right="0.2")
        self.assertFalse(Job.objects.exists())

    def test_images_rejected(self, delay):
        self.client.force_login(self.alice)
        self.post(self.image)
        self.assertFalse(Job.objects.exists())

    def test_viewer_cannot_start(self, delay):
        ProjectMember.objects.create(project=self.project, user=self.bob, role="viewer")
        self.client.force_login(self.bob)
        self.assertEqual(self.post(self.video).status_code, 403)

    def test_asset_page_has_keyframes_tab_and_zone_editor(self, delay):
        self.client.force_login(self.alice)
        r = self.client.get(reverse("assets:detail", args=[self.video.pk]) + "?tab=keyframes")
        self.assertContains(r, "Extract keyframes")
        self.assertContains(r, "data-wz")
        self.assertContains(r, 'name="zone_left"')
        r = self.client.get(reverse("assets:detail", args=[self.image.pk]))
        self.assertNotContains(r, "Extract keyframes")

    def test_api_start(self, delay):
        self.client.force_login(self.alice)
        r = self.client.post("/api/jobs/keyframes", {"asset_id": str(self.video.pk), "params": {"cooldown_s": 5}},
                             content_type="application/json")
        self.assertEqual(r.status_code, 201, r.content)
        self.assertEqual(r.json()["params"]["cooldown_s"], 5.0)


@override_settings(MEDIA_ROOT=TMP, UPLOAD_TMP_DIR=Path(TMP) / "tmp")
class KeyframeResultsTests(TestCase):
    """A finished keyframe job, built by hand (the worker-side pipeline is tested in test_vision_worker)."""

    def setUp(self):
        User = get_user_model()
        self.alice = User.objects.create_user("alice", password="pw-123456!")
        self.bob = User.objects.create_user("bob", password="pw-123456!")
        self.project = Project.objects.create(owner=self.alice, name="P")
        self.video = ingest_upload(self.project, upload("v.mp4", mp4_bytes(seconds=2)), self.alice)
        self.job = Job.objects.create(project=self.project, asset=self.video, type="keyframes", status="done",
                                      params=KeyframeParams(group_similar=True).model_dump(mode="json"),
                                      result={"n_keyframes": 2, "n_crops": 3, "n_groups": 2,
                                              "keyframes_per_class": {"car": 2}, "frames_total": 20,
                                              "frames_checked": 10, "frames_with_motion": 5, "frames_detected": 2})
        out = self.job.output_dir
        (out / "keyframes").mkdir(parents=True)
        (out / "crops").mkdir()
        self.kfs = []
        for n in (1, 2):
            (out / f"keyframes/kf{n:04d}.jpg").write_bytes(jpeg_bytes())
            (out / f"keyframes/kf{n:04d}_annotated.jpg").write_bytes(jpeg_bytes())
            self.kfs.append(Keyframe.objects.create(job=self.job, number=n, frame_idx=n * 10, t_s=n * 1.0,
                                                    image=f"keyframes/kf{n:04d}.jpg",
                                                    annotated=f"keyframes/kf{n:04d}_annotated.jpg",
                                                    classes=["car"], n_detections=1))
        g1 = CropGroup.objects.create(job=self.job, number=1, class_name="car", size=2)
        g2 = CropGroup.objects.create(job=self.job, number=2, class_name="car", size=1)
        vecs = [[1, 0, 0], [0.9, 0.1, 0], [0, 1, 0]]
        self.crops = []
        for i, (kf, g, v) in enumerate(zip([self.kfs[0], self.kfs[1], self.kfs[1]], [g1, g1, g2], vecs)):
            name = f"crops/kf{kf.number:04d}_{i:02d}.jpg"
            (out / name).write_bytes(jpeg_bytes(20, 20))
            self.crops.append(Crop.objects.create(job=self.job, keyframe=kf, class_id=2, class_name="car", conf=0.9,
                                                  bbox=[0, 0, 10, 10], image=name, group=g, embedding=v))

    def test_page_shows_gallery_and_groups(self):
        self.client.force_login(self.alice)
        r = self.client.get(reverse("jobs:detail", args=[self.job.pk]))
        self.assertContains(r, "Look-alike groups")
        self.assertContains(r, "kf0001_annotated.jpg")
        r = self.client.get(reverse("jobs:detail", args=[self.job.pk]) + "?kf_view=clean&kf_class=car")
        self.assertContains(r, "keyframes/kf0002.jpg")

    def test_files_served_and_paths_locked_down(self):
        self.client.force_login(self.alice)
        ok = self.client.get(reverse("jobs:file", args=[self.job.pk, "keyframes/kf0001.jpg"]))
        self.assertEqual(ok.status_code, 200)
        for bad in ("../../../etc/passwd", "keyframes/../crops/kf0001_00.jpg", "keyframes/x.jpg", "other/kf0001.jpg"):
            self.assertEqual(self.client.get(f"/jobs/{self.job.pk}/file/{bad}").status_code, 404, bad)
        self.client.force_login(self.bob)
        self.assertEqual(self.client.get(reverse("jobs:file", args=[self.job.pk, "keyframes/kf0001.jpg"])).status_code, 404)

    def test_similar_ranks_by_cosine_distance(self):
        self.client.force_login(self.alice)
        r = self.client.get(reverse("jobs:crop-similar", args=[self.crops[0].pk]))
        self.assertEqual(r.status_code, 200)
        self.assertEqual([c.pk for c in r.context["similar"]], [self.crops[1].pk, self.crops[2].pk])
        self.client.force_login(self.bob)
        self.assertEqual(self.client.get(reverse("jobs:crop-similar", args=[self.crops[0].pk])).status_code, 404)

    def test_zip_has_frames_grouped_crops_and_manifest(self):
        self.client.force_login(self.alice)
        r = self.client.get(reverse("jobs:keyframes-zip", args=[self.job.pk]))
        self.assertEqual(r.status_code, 200)
        z = zipfile.ZipFile(io.BytesIO(b"".join(r.streaming_content) if r.streaming else r.content))
        names = set(z.namelist())
        self.assertIn("keyframes/kf0001.jpg", names)
        self.assertIn("crops/group_001_car/kf0001_00.jpg", names)
        self.assertIn("crops/group_002_car/kf0002_02.jpg", names)
        import json

        m = json.loads(z.read("manifest.json"))
        self.assertEqual(m["asset_sha256"], self.video.sha256)
        self.assertEqual(len(m["keyframes"]), 2)

    def test_api_lists_keyframes(self):
        self.client.force_login(self.alice)
        r = self.client.get(f"/api/jobs/{self.job.pk}/keyframes")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()[1]["objects"][1]["group"], 2)

    def test_deleting_job_removes_files(self):
        out = self.job.output_dir
        self.job.delete()
        self.assertFalse(out.exists())


@override_settings(MEDIA_ROOT=TMP)
class KeyframeDefaultsTests(TestCase):
    def test_staff_can_save_keyframe_defaults(self):
        admin = get_user_model().objects.create_superuser("root", "r@example.com", "pw-123456!")
        self.client.force_login(admin)
        self.assertContains(self.client.get(reverse("sitesettings:edit")), "Keyframe defaults")
        r = self.client.post(reverse("sitesettings:edit"), {
            "section": "keyframes", "conf": "0.4", "imgsz": "640", "zone_left": "0", "zone_top": "0.5",
            "zone_right": "1", "zone_bottom": "1", "cooldown_s": "10", "check_every_n": "5", "use_motion": "on",
            "save_annotated": "on", "group_similar": "on", "similarity_threshold": "0.7"})
        self.assertEqual(r.status_code, 302)
        d = keyframe_defaults()
        self.assertEqual((d.conf, d.zone_top, d.cooldown_s, d.check_every_n, d.group_similar, d.similarity_threshold),
                         (0.4, 0.5, 10.0, 5, True, 0.7))
