"""End-to-end detection on real models. Runs only in the worker image (needs torch + ultralytics):
    docker compose run --rm worker python manage.py test tests.test_vision_worker
"""

import importlib.util
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from django.contrib.auth import get_user_model
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import TestCase, override_settings

HAS_ML = importlib.util.find_spec("ultralytics") is not None
TMP = tempfile.mkdtemp()


@unittest.skipUnless(HAS_ML, "worker-only test (needs ultralytics)")
@override_settings(MEDIA_ROOT=TMP, UPLOAD_TMP_DIR=Path(TMP) / "tmp", CELERY_TASK_ALWAYS_EAGER=True)
class DetectionEndToEndTests(TestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        from config.celery import app

        app.conf.task_always_eager = True
        from ultralytics.utils import ASSETS

        cls.bus = Path(ASSETS) / "bus.jpg"

    def setUp(self):
        from assets.services import ingest_upload
        from mlmodels.tasks import register_bundled
        from projects.models import Project

        register_bundled()
        self.user = get_user_model().objects.create_user("w", password="pw-123456!")
        self.project = Project.objects.create(owner=self.user, name="E2E")
        self.ingest = lambda name, data: ingest_upload(self.project, SimpleUploadedFile(name, data), self.user)

    def _run(self, asset, **params):
        from jobs.schemas import DetectParams
        from jobs.services import create_detect_job

        job = create_detect_job(self.user, asset, DetectParams(**params))
        job.refresh_from_db()
        return job

    def test_bundled_models_registered_with_classes(self):
        from mlmodels.models import MLModel

        coco = MLModel.default_for("detect")
        obb = MLModel.default_for("obb")
        self.assertEqual(coco.task, "detect")
        self.assertEqual(coco.class_names["0"], "person")
        self.assertEqual(obb.task, "obb")
        self.assertIn("plane", obb.class_names.values())

    def test_image_detection(self):
        asset = self.ingest("bus.jpg", self.bus.read_bytes())
        job = self._run(asset, conf=0.25)
        self.assertEqual(job.status, "done", job.error)
        names = {c["class_name"] for c in job.result["classes"]}
        self.assertIn("person", names)
        self.assertIn("bus", names)
        self.assertTrue((job.output_dir / "annotated.jpg").is_file())

    def test_class_filter(self):
        asset = self.ingest("bus.jpg", self.bus.read_bytes())
        job = self._run(asset, conf=0.25, classes=[5])  # bus only
        self.assertEqual({c["class_name"] for c in job.result["classes"]}, {"bus"})

    def test_video_detection_with_tracking(self):
        out = Path(TMP) / "pan.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-loop", "1", "-i", str(self.bus), "-t", "3", "-r", "10",
                        "-vf", "crop=640:640:x='t*40':y=100,scale=640:640", "-pix_fmt", "yuv420p", str(out)],
                       check=True)
        asset = self.ingest("pan.mp4", out.read_bytes())
        job = self._run(asset, conf=0.3, vid_stride=2, track=True)
        self.assertEqual(job.status, "done", job.error)
        self.assertEqual(job.result["frames_total"], 30)
        self.assertEqual(job.result["frames_processed"], 15)
        dets = job.detections.all()
        self.assertTrue(dets.filter(class_name="person").exists())
        self.assertTrue(dets.exclude(track_id=None).exists(), "tracking should assign IDs")
        self.assertTrue(dets.exclude(t_s=None).exists())
        video = job.output_dir / "annotated.mp4"
        codec = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                "stream=codec_name", "-of", "csv=p=0", str(video)],
                               capture_output=True, text=True).stdout.strip()
        self.assertEqual(codec, "h264", "browser-playable output expected")
        tl = job.result.get("timeline")
        self.assertTrue(tl and tl["n_objects"] > 0, "video jobs get a timeline")
        self.assertTrue(job.tracked_objects.exists())
        self.assertTrue(job.result.get("thumbs"), "thumbnails cut for tracks")
        key = next(iter(job.result["thumbs"]))
        self.assertTrue((job.output_dir / "thumbs" / f"{key}.jpg").is_file())

    def test_deleting_job_removes_outputs(self):
        asset = self.ingest("bus.jpg", self.bus.read_bytes())
        job = self._run(asset)
        out_dir = job.output_dir
        self.assertTrue(out_dir.is_dir())
        job.delete()
        self.assertFalse(out_dir.exists())

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(TMP, ignore_errors=True)
        super().tearDownClass()


@unittest.skipUnless(HAS_ML, "worker-only test (needs ultralytics)")
@override_settings(MEDIA_ROOT=TMP, UPLOAD_TMP_DIR=Path(TMP) / "tmp", CELERY_TASK_ALWAYS_EAGER=True)
class KeyframesEndToEndTests(TestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        from config.celery import app
        from ultralytics.utils import ASSETS

        app.conf.task_always_eager = True
        cls.bus = Path(ASSETS) / "bus.jpg"
        Path(TMP).mkdir(parents=True, exist_ok=True)
        cls.pan = Path(TMP) / "kf_pan.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-loop", "1", "-i", str(cls.bus), "-t", "4", "-r", "10",
                        "-vf", "crop=640:640:x='t*40':y=100,scale=640:640", "-pix_fmt", "yuv420p", str(cls.pan)],
                       check=True)
        cls.still = Path(TMP) / "kf_still.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-loop", "1", "-i", str(cls.bus), "-t", "3", "-r", "10",
                        "-vf", "crop=640:640:0:100", "-pix_fmt", "yuv420p", str(cls.still)], check=True)

    def setUp(self):
        from assets.services import ingest_upload
        from mlmodels.tasks import register_bundled
        from projects.models import Project

        register_bundled()
        self.user = get_user_model().objects.create_user("k", password="pw-123456!")
        self.project = Project.objects.create(owner=self.user, name="KF")
        self.ingest = lambda p: ingest_upload(self.project, SimpleUploadedFile(p.name, p.read_bytes()), self.user)

    def _run(self, asset, **params):
        from jobs.schemas import KeyframeParams
        from jobs.services import create_keyframe_job

        job = create_keyframe_job(self.user, asset, KeyframeParams(**params))
        job.refresh_from_db()
        self.assertEqual(job.status, "done", job.error)
        return job

    def test_motion_cooldown_and_outputs(self):
        job = self._run(self.ingest(self.pan), conf=0.3, check_every_n=1, cooldown_s=1.0, save_crops=True)
        kfs = list(job.keyframes.all())
        self.assertGreaterEqual(len(kfs), 2)
        # Cooldown is per class: every keyframe must contain a class not seen in a keyframe in the last 1 s.
        last_seen: dict[str, float] = {}
        for kf in kfs:
            fresh = [c for c in kf.classes if kf.t_s - last_seen.get(c, -1e9) >= 1.0 - 1e-6]
            self.assertTrue(fresh, f"keyframe at {kf.t_s}s has no class out of cooldown: {kf.classes} {last_seen}")
            for c in kf.classes:
                last_seen[c] = kf.t_s
        kf = kfs[0]
        self.assertTrue((job.output_dir / kf.image).is_file())
        self.assertTrue((job.output_dir / kf.annotated).is_file())
        self.assertIn("person", kf.classes)
        crop = job.crops.exclude(image="").first()
        self.assertTrue((job.output_dir / crop.image).is_file())
        self.assertGreater(job.result["frames_with_motion"], 0)

    def test_static_video_has_no_motion(self):
        asset = self.ingest(self.still)
        job = self._run(asset, conf=0.3, check_every_n=1, use_motion=True)
        self.assertEqual(job.result["n_keyframes"], 0)
        self.assertEqual(job.result["frames_with_motion"], 0)
        # Without motion gating it detects, but the identical frames after the cooldown are deduplicated.
        job = self._run(asset, conf=0.3, check_every_n=1, use_motion=False, cooldown_s=0.5, dedupe_hamming=6)
        self.assertEqual(job.result["n_keyframes"], 1)
        job = self._run(asset, conf=0.3, check_every_n=1, use_motion=False, cooldown_s=0.5, dedupe_hamming=0)
        self.assertGreater(job.result["n_keyframes"], 1)

    def test_detections_stay_inside_watch_zone(self):
        asset = self.ingest(self.pan)
        job = self._run(asset, conf=0.25, check_every_n=2, cooldown_s=0.5, zone_right=0.5)
        self.assertGreater(job.crops.count(), 0)
        limit = 0.5 * asset.width + 1
        self.assertTrue(all(c.bbox[2] <= limit for c in job.crops.all()))

    def test_grouping_stores_embeddings(self):
        job = self._run(self.ingest(self.pan), conf=0.3, check_every_n=1, cooldown_s=0.5, group_similar=True)
        self.assertGreater(job.result["n_groups"], 0)
        crops = job.crops.exclude(image="")
        self.assertTrue(crops.exists(), "grouping saves crops even when save_crops is off")
        self.assertFalse(crops.filter(embedding=None).exists())
        self.assertEqual(len(crops.first().embedding), 256)
        self.assertEqual(sum(g.size for g in job.crop_groups.all()), crops.count())


@unittest.skipUnless(HAS_ML, "worker-only test (needs OpenCV)")
class PanoramaHelperTests(unittest.TestCase):
    def test_largest_rectangle(self):
        import numpy as np

        from vision.panorama import largest_rectangle

        m = np.zeros((10, 12), np.uint8)
        m[2:8, 1:11] = 1
        m[0:10, 5] = 1  # a thin column sticking out shouldn't win
        self.assertEqual(largest_rectangle(m), (1, 2, 10, 6))

    def test_overlay_mask_finds_a_fixed_watermark(self):
        import cv2
        import numpy as np

        from vision.panorama import overlay_mask

        from ultralytics.utils import ASSETS

        scene = cv2.resize(cv2.imread(str(Path(ASSETS) / "bus.jpg")), (1200, 1600))[500:900]
        frames = []
        for x in range(0, 800, 80):
            f = scene[:, x:x + 400].copy()
            cv2.putText(f, "@mark", (20, 370), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            frames.append(f)
        m = overlay_mask(frames)
        self.assertIsNotNone(m)
        self.assertEqual(m[360, 60], 0, "the watermark is masked")
        self.assertEqual(m[100, 200], 255, "the scene is not")
        self.assertLess((m == 0).mean(), 0.05)
        self.assertIsNone(overlay_mask([frames[0]] * 8), "a camera that never moves: don't mask the scene")


@unittest.skipUnless(HAS_ML, "worker-only test (needs ultralytics)")
@override_settings(MEDIA_ROOT=TMP, UPLOAD_TMP_DIR=Path(TMP) / "tmp", CELERY_TASK_ALWAYS_EAGER=True)
class PanoramaEndToEndTests(TestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        from config.celery import app
        from ultralytics.utils import ASSETS

        app.conf.task_always_eager = True
        bus = Path(ASSETS) / "bus.jpg"  # 810 x 1080
        Path(TMP).mkdir(parents=True, exist_ok=True)
        cls.pan = Path(TMP) / "pano_pan.mp4"  # a 400x300 window panning right across the picture
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-loop", "1", "-i", str(bus), "-t", "5", "-r", "10",
                        "-vf", "crop=400:300:x='t*80':y=150", "-pix_fmt", "yuv420p", str(cls.pan)], check=True)
        cls.flat = Path(TMP) / "pano_flat.mp4"  # nothing to match
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=gray:s=320x240:d=3:r=10",
                        "-pix_fmt", "yuv420p", str(cls.flat)], check=True)

    def setUp(self):
        from assets.services import ingest_upload
        from mlmodels.tasks import register_bundled
        from projects.models import Project

        register_bundled()
        self.user = get_user_model().objects.create_user("p", password="pw-123456!")
        self.project = Project.objects.create(owner=self.user, name="Pano")
        self.ingest = lambda p: ingest_upload(self.project, SimpleUploadedFile(p.name, p.read_bytes()), self.user)

    def _run(self, asset, **params):
        from jobs.schemas import PanoramaParams
        from jobs.services import create_panorama_job

        job = create_panorama_job(self.user, asset, PanoramaParams(**params))
        job.refresh_from_db()
        return job

    def test_pan_is_stitched(self):
        job = self._run(self.ingest(self.pan), interval_s=0.5, blur_reject=0)
        self.assertEqual(job.status, "done", job.error)
        pano = job.panorama
        self.assertTrue((job.output_dir / "panorama.jpg").is_file())
        self.assertGreater(pano.width, 600, "wider than one 400 px frame")
        self.assertLess(pano.width, 1000)
        self.assertGreater(pano.height, 200)
        self.assertGreaterEqual(pano.n_frames, 8)
        statuses = {f["status"] for f in job.result["frames"]}
        self.assertIn("used", statuses)
        self.assertTrue((job.output_dir / "frames" / "f001.jpg").is_file())
        self.assertTrue(any(f["masked_frac"] > 0 for f in job.result["frames"]), "YOLO masked the people")

    def test_featureless_video_fails_with_a_hint(self):
        job = self._run(self.ingest(self.flat), interval_s=0.5, mask_objects=False)
        self.assertEqual(job.status, "failed")
        self.assertTrue(job.result.get("hint"), job.error)
        self.assertTrue(job.result.get("frames"))
