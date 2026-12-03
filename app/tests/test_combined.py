"""Video analysis that also saves keyframes in the same pass (detect run + params.keyframes)."""

import csv
import io
import tempfile
import zipfile
from pathlib import Path
from unittest import mock

from django.contrib.auth import get_user_model
from django.http import QueryDict
from django.test import TestCase, override_settings
from django.urls import reverse

from assets.services import ingest_upload
from jobs.export import build_export
from jobs.forms import detect_params_from_post
from jobs.models import Crop, Job, Keyframe
from jobs.schemas import DetectKeyframes, DetectParams, ExportParams
from mlmodels.models import MLModel
from projects.models import Project

from .helpers import jpeg_bytes, mp4_bytes, upload

TMP = tempfile.mkdtemp()


class CombinedParamsTests(TestCase):
    def test_form_without_keyframes(self):
        self.assertIsNone(detect_params_from_post(QueryDict("conf=0.3&track=on")).keyframes)

    def test_form_with_keyframes(self):
        p = detect_params_from_post(QueryDict(
            "conf=0.3&track=on&with_keyframes=on&kf_min_conf=0.6&zone_left=0.25&zone_top=0&zone_right=1"
            "&zone_bottom=1&cooldown_s=5&max_keyframes=20&dedupe_hamming=4&save_crops=on&group_similar=on"
            "&similarity_threshold=0.7&crop_padding=0.05"))
        k = p.keyframes
        self.assertEqual((k.min_conf, k.zone, k.cooldown_s, k.max_keyframes, k.dedupe_hamming),
                         (0.6, (0.25, 0.0, 1.0, 1.0), 5.0, 20, 4))
        self.assertEqual((k.save_annotated, k.save_crops, k.group_similar, k.similarity_threshold),
                         (False, True, True, 0.7))

    def test_bad_zone_rejected(self):
        from pydantic import ValidationError

        with self.assertRaises(ValidationError):
            DetectKeyframes(zone_left=0.8, zone_right=0.2)


@override_settings(MEDIA_ROOT=TMP, UPLOAD_TMP_DIR=Path(TMP) / "tmp")
@mock.patch("jobs.tasks.run_detect.delay", return_value=mock.Mock(id="celery-d"))
class CombinedStartTests(TestCase):
    def setUp(self):
        MLModel.objects.create(name="COCO", bundled_name="yolo26n.pt", task="detect", status="ready",
                               class_names={"0": "person", "2": "car"})
        self.alice = get_user_model().objects.create_user("alice", password="pw-123456!")
        self.project = Project.objects.create(owner=self.alice, name="P")
        self.video = ingest_upload(self.project, upload("v.mp4", mp4_bytes(seconds=2)), self.alice)
        self.image = ingest_upload(self.project, upload("a.jpg", jpeg_bytes()), self.alice)
        self.client.force_login(self.alice)

    def test_video_page_offers_combined_run(self, delay):
        r = self.client.get(reverse("assets:detail", args=[self.video.pk]))
        self.assertContains(r, "Run analysis")
        self.assertContains(r, 'name="with_keyframes"')
        self.assertContains(r, 'name="kf_min_conf"')
        r = self.client.get(reverse("assets:detail", args=[self.image.pk]))
        self.assertNotContains(r, 'name="with_keyframes"')

    def test_start_with_and_without_keyframes(self, delay):
        url = reverse("jobs:detect-create", args=[self.video.pk])
        self.client.post(url, {"conf": "0.25", "track": "on", "with_keyframes": "on", "kf_min_conf": "0.5",
                               "cooldown_s": "3", "save_annotated": "on"})
        self.client.post(url, {"conf": "0.25", "track": "on"})
        with_kf, without = Job.objects.filter(type="detect").order_by("created_at")
        self.assertEqual(with_kf.params["keyframes"]["min_conf"], 0.5)
        self.assertTrue(with_kf.params["keyframes"]["save_annotated"])
        self.assertIsNone(without.params["keyframes"])


@override_settings(MEDIA_ROOT=TMP, UPLOAD_TMP_DIR=Path(TMP) / "tmp")
class CombinedResultTests(TestCase):
    """A finished combined run, built by hand (the worker pipeline is tested in test_vision_worker)."""

    def setUp(self):
        MLModel.objects.create(name="COCO", bundled_name="yolo26n.pt", task="detect", status="ready",
                               class_names={str(i): f"c{i}" for i in range(10)})
        self.alice = get_user_model().objects.create_user("alice", password="pw-123456!")
        self.project = Project.objects.create(owner=self.alice, name="P")
        self.video = ingest_upload(self.project, upload("v.mp4", mp4_bytes(seconds=2)), self.alice)
        params = DetectParams(track=True, keyframes=DetectKeyframes()).model_dump(mode="json")
        self.job = Job.objects.create(project=self.project, asset=self.video, type="detect", status="done",
                                      params=params, created_by=self.alice,
                                      result={"total_detections": 4, "classes": [], "frames_total": 20,
                                              "frames_processed": 20, "outputs": {},
                                              "n_keyframes": 2, "n_crops": 2, "n_groups": 0,
                                              "keyframes_per_class": {"person": 2}})
        out = self.job.output_dir
        (out / "keyframes").mkdir(parents=True)
        (out / "crops").mkdir()
        for n in (1, 2):
            (out / f"keyframes/kf{n:04d}.jpg").write_bytes(jpeg_bytes())
            (out / f"keyframes/kf{n:04d}_annotated.jpg").write_bytes(jpeg_bytes())
            kf = Keyframe.objects.create(job=self.job, number=n, frame_idx=n * 10, t_s=n * 1.0,
                                         image=f"keyframes/kf{n:04d}.jpg",
                                         annotated=f"keyframes/kf{n:04d}_annotated.jpg",
                                         classes=["person"], n_detections=1)
            (out / f"crops/kf{n:04d}_00.jpg").write_bytes(jpeg_bytes(20, 20))
            Crop.objects.create(job=self.job, keyframe=kf, class_id=0, class_name="person", conf=0.9,
                                bbox=[0, 0, 10, 10], image=f"crops/kf{n:04d}_00.jpg", track_id=n + 6)
        self.client.force_login(self.alice)

    def test_detail_page_shows_keyframes(self):
        r = self.client.get(reverse("jobs:detail", args=[self.job.pk]))
        self.assertContains(r, "+ keyframes</h1>")
        self.assertContains(r, 'id="keyframes"')
        self.assertContains(r, "kf0001_annotated.jpg")
        self.assertContains(r, reverse("jobs:keyframes-zip", args=[self.job.pk]))
        self.assertContains(r, "Stitch selected into a panorama")
        r = self.client.get(reverse("jobs:detail", args=[self.job.pk]) + "?kf_view=clean&kf_class=person")
        self.assertContains(r, "keyframes/kf0002.jpg")
        self.assertNotContains(r, "kf0002_annotated.jpg")

    def test_keyframes_zip(self):
        r = self.client.get(reverse("jobs:keyframes-zip", args=[self.job.pk]))
        self.assertEqual(r.status_code, 200)
        z = zipfile.ZipFile(io.BytesIO(b"".join(r.streaming_content) if r.streaming else r.content))
        self.assertIn("keyframes/kf0001.jpg", z.namelist())

    def test_plain_detect_run_has_no_keyframes_section_or_zip(self):
        plain = Job.objects.create(project=self.project, asset=self.video, type="detect", status="done",
                                   params=DetectParams().model_dump(mode="json"),
                                   result={"total_detections": 0, "classes": [], "outputs": {}})
        r = self.client.get(reverse("jobs:detail", args=[plain.pk]))
        self.assertNotContains(r, 'id="keyframes"')
        self.assertEqual(self.client.get(reverse("jobs:keyframes-zip", args=[plain.pk])).status_code, 404)

    def test_run_list_mentions_keyframes(self):
        r = self.client.get(reverse("assets:detail", args=[self.video.pk]))
        self.assertContains(r, "4 detections · 2 keyframes")

    def test_export_includes_keyframes_and_track_ids(self):
        ex = Job.objects.create(project=self.project, type="export", created_by=self.alice,
                                params=ExportParams().model_dump())
        res = build_export(ex, lambda *a: None, lambda: False)
        z = zipfile.ZipFile(ex.output_dir / res["outputs"]["export"])
        objects = [n for n in z.namelist() if n.endswith("objects.csv")]
        self.assertEqual(len(objects), 1)
        folder = objects[0][: -len("objects.csv")]
        self.assertIn(folder + "keyframes.csv", z.namelist())
        self.assertIn(folder + "keyframes/kf0001.jpg", z.namelist())
        rows = list(csv.DictReader(io.StringIO(z.read(objects[0]).decode())))
        self.assertEqual(sorted(r["track_id"] for r in rows), ["7", "8"])

    @mock.patch("jobs.tasks.run_panorama.delay", return_value=mock.Mock(id="celery-p"))
    def test_stitch_from_detect_run(self, delay):
        r = self.client.post(reverse("jobs:panorama-from-keyframes", args=[self.job.pk]), {"keyframes": ["1", "2"],
                                                                                         "stitch_mode": "panorama"})
        pano = Job.objects.get(type="panorama")
        self.assertRedirects(r, reverse("jobs:detail", args=[pano.pk]), fetch_redirect_response=False)
        self.assertEqual(pano.params["keyframe_job_id"], str(self.job.pk))
