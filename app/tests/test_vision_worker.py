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


@unittest.skipUnless(HAS_ML, "worker-only test (needs OpenCV)")
class TilingHelperTests(unittest.TestCase):
    def test_grid_covers_the_image_with_full_size_tiles(self):
        from vision.tiling import grid_shape, tile_grid

        tiles = tile_grid(2500, 1000, 1024, 0.2)
        self.assertEqual(grid_shape(2500, 1000, 1024, 0.2), (3, 1))
        self.assertEqual(len(tiles), 3)
        self.assertEqual((tiles[0][0], tiles[-1][2]), (0, 2500))  # first starts at 0, last ends flush
        self.assertTrue(all(x1 - x0 == 1024 for x0, _, x1, _ in tiles))
        self.assertEqual(tile_grid(500, 400, 1024, 0.2), [(0, 0, 500, 400)])

    def test_merge(self):
        from vision.tiling import merge

        def det(cls, conf, x0, y0, x1, y1, edge=False):
            return {"class_id": cls, "class_name": str(cls), "conf": conf, "_edge": edge, "bbox": [x0, y0, x1, y1],
                    "polygon": [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]}

        self.assertEqual(len(merge([det(1, .9, 0, 0, 100, 50), det(1, .8, 2, 1, 101, 52)], 0.5)), 1)
        self.assertEqual(len(merge([det(1, .9, 0, 0, 100, 50), det(2, .8, 2, 1, 101, 52)], 0.5)), 2)  # other class
        # the cut-off half (inside the whole object) goes, even with a higher confidence
        kept = merge([det(1, .7, 0, 0, 100, 50), det(1, .95, 0, 0, 45, 50, edge=True)], 0.5)
        self.assertEqual([d["conf"] for d in kept], [0.7])
        self.assertNotIn("_edge", kept[0])
        self.assertEqual(len(merge([det(1, .9, 0, 0, 100, 50), det(1, .9, 300, 0, 400, 50)], 0.5)), 2)
        lone_piece = [det(1, .9, 0, 0, 40, 40, edge=True)]
        self.assertEqual(len(merge(lone_piece, 0.5)), 1)
        self.assertEqual(len(merge(lone_piece, 0.5, drop_cut=True)), 0)

    def test_unrotate_maps_turned_boxes_back(self):
        import numpy as np

        from vision.tiling import unrotate

        W, H = 300, 200
        img = np.zeros((H, W), np.uint8)
        img[40:60, 100:180] = 255  # an 80 × 20 object at x 100-180, y 40-60
        for k in (1, 2, 3):
            ys, xs = np.nonzero(np.rot90(img, k))
            x0, y0, x1, y1 = float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)
            d = {"polygon": [[x0, y0], [x1, y0], [x1, y1], [x0, y1]], "bbox": [x0, y0, x1, y1]}
            unrotate(d, k, W, H)
            self.assertEqual(d["bbox"], [100.0, 40.0, 180.0, 60.0], f"turn {k}")
            self.assertEqual(len(d["polygon"]), 4)


@unittest.skipUnless(HAS_ML, "worker-only test (needs ultralytics)")
@override_settings(MEDIA_ROOT=TMP, UPLOAD_TMP_DIR=Path(TMP) / "tmp", CELERY_TASK_ALWAYS_EAGER=True)
class SatelliteEndToEndTests(TestCase):
    """A 2400×1600 GeoTIFF with the bus photo pasted in twice, analysed in 640 px tiles."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        import cv2
        import numpy as np
        import rasterio
        from rasterio.transform import from_origin
        from ultralytics.utils import ASSETS

        from config.celery import app

        app.conf.task_always_eager = True
        bus = cv2.cvtColor(cv2.imread(str(Path(ASSETS) / "bus.jpg")), cv2.COLOR_BGR2RGB)  # 810 x 1080
        canvas = np.full((1600, 2400, 3), 90, np.uint8)
        canvas[200:1280, 100:910] = bus
        canvas[300:1380, 1450:2260] = bus
        Path(TMP).mkdir(parents=True, exist_ok=True)
        cls.tif = Path(TMP) / "twobus.tif"
        with rasterio.open(cls.tif, "w", driver="GTiff", width=2400, height=1600, count=3, dtype="uint8",
                           crs="EPSG:32630", transform=from_origin(600000, 5640000, 0.1, 0.1)) as ds:
            ds.write(canvas.transpose(2, 0, 1))

    def setUp(self):
        from assets.services import ingest_upload
        from mlmodels.tasks import register_bundled
        from projects.models import Project

        register_bundled()
        self.user = get_user_model().objects.create_user("s", password="pw-123456!")
        self.project = Project.objects.create(owner=self.user, name="Sat")
        self.asset = ingest_upload(self.project, SimpleUploadedFile("twobus.tif", self.tif.read_bytes()), self.user)

    def _run(self, **params):
        from jobs.schemas import SatelliteParams
        from jobs.services import create_satellite_jobs

        job = create_satellite_jobs(self.user, [self.asset], SatelliteParams(**params))[0]
        job.refresh_from_db()
        return job

    def test_tiled_detection_with_coordinates(self):
        from mlmodels.models import MLModel

        coco = MLModel.default_for("detect")
        job = self._run(model_id=coco.pk, imgsz=640, tile_size=640, tile_overlap=0.25, conf=0.4)
        self.assertEqual(job.status, "done", job.error)
        r = job.result
        self.assertEqual((r["width"], r["height"], r["tiles"]), (2400, 1600, 15))  # 5 × 3 at a 480 px step
        self.assertEqual(r["gsd_source"], "geotiff")
        self.assertGreater(r["merged_away"], 0)
        dets = list(job.detections.all())
        people = [d for d in dets if d.class_name == "person"]
        buses = [d for d in dets if d.class_name == "bus"]
        self.assertGreaterEqual(len(people), 6, "people in both copies")
        self.assertTrue(1 <= len(buses) <= 3, f"{len(buses)} buses: duplicates were not merged")
        for d in dets:
            self.assertEqual(len(d.polygon), 4)
            self.assertIsNotNone(d.lon)
            self.assertGreater(d.length_m, 0)
        w, s, e, n = self.asset.geo["bounds_lonlat"]
        self.assertTrue(all(w <= d.lon <= e and s <= d.lat <= n for d in dets))
        # size in metres = size in pixels × 0.1 m/pixel (the GeoTIFF's ground resolution)
        import math

        top = max(people, key=lambda d: d.conf)
        px = max(math.dist(top.polygon[0], top.polygon[1]), math.dist(top.polygon[1], top.polygon[2]))
        self.assertAlmostEqual(top.length_m, px * 0.1, delta=px * 0.01)
        self.assertTrue((job.output_dir / "view.jpg").is_file() and (job.output_dir / "annotated.jpg").is_file())
        # every object cut out of the full-resolution image
        import cv2

        from vision.cropbox import crop_rel, crop_window

        self.assertEqual(r["crops"], len(dets))
        d = dets[0]
        crop = cv2.imread(str(job.output_dir / crop_rel(d.pk)))
        x0, y0, x1, y1 = crop_window([d.x1, d.y1, d.x2, d.y2], 2400, 1600)
        self.assertEqual(crop.shape[:2], (y1 - y0, x1 - x0))
        self.client.force_login(self.user)
        g = self.client.get(f"/api/jobs/{job.pk}/geojson").json()
        self.assertEqual(len(g["features"]), len(dets))

    def test_obb_model_runs(self):
        job = self._run(tiling=False)
        self.assertEqual(job.status, "done", job.error)
        self.assertEqual(job.result["model_task"], "obb")
        self.assertEqual(job.result["tiles"], 0)

    def test_rotation_passes(self):
        from mlmodels.models import MLModel

        coco = MLModel.default_for("detect")
        job = self._run(model_id=coco.pk, imgsz=640, tile_size=640, tile_overlap=0.25, conf=0.4,
                        rotation_passes=True)
        self.assertEqual(job.status, "done", job.error)
        r = job.result
        self.assertEqual((r["rotations"], r["tiles"]), (4, 15))
        self.assertGreaterEqual(r["found_by_rotation"], 0)
        dets = list(job.detections.all())
        buses = [d for d in dets if d.class_name == "bus"]
        self.assertTrue(1 <= len(buses) <= 3, f"{len(buses)} buses: the four angles were not merged")
        self.assertGreaterEqual(len([d for d in dets if d.class_name == "person"]), 6)
        for d in dets:  # every box turned back onto the 2400 × 1600 original
            self.assertTrue(0 <= d.x1 < d.x2 <= 2400 and 0 <= d.y1 < d.y2 <= 1600, d.polygon)
            self.assertTrue(all(-2 <= x <= 2402 and -2 <= y <= 1602 for x, y in d.polygon))


@unittest.skipUnless(HAS_ML, "worker-only test (needs OpenCV)")
class KeyframeSelectorTests(unittest.TestCase):
    """The rules the combined run uses to pick keyframes from detections it already has."""

    def setUp(self):
        self.out = Path(tempfile.mkdtemp())
        self.rng = __import__("numpy").random.default_rng(0)

    def tearDown(self):
        shutil.rmtree(self.out, ignore_errors=True)

    def _sel(self, **kw):
        from vision.keyframes import KeyframeParams, KeyframeSelector

        min_conf, rearm = kw.pop("min_conf", 0.0), kw.pop("rearm", True)
        p = KeyframeParams(**{"cooldown_s": 3.0, "dedupe_hamming": 0, "save_annotated": False, **kw})
        return KeyframeSelector(p, (200, 100), self.out, min_conf=min_conf, rearm_when_away=rearm)

    def _frame(self):
        return self.rng.integers(0, 255, (100, 200, 3), dtype="uint8")  # different every time: no dedupe hits

    @staticmethod
    def _det(name="person", tid=None, box=(10, 10, 50, 50), conf=0.9):
        return {"class_id": 0, "class_name": name, "conf": conf, "bbox": list(box), "track_id": tid}

    def test_per_track_new_object_triggers_while_first_in_view(self):
        s = self._sel()
        s.feed(self._frame(), 0, 0.0, [self._det(tid=1)])
        s.feed(self._frame(), 5, 0.5, [self._det(tid=1)])                      # same person: no new keyframe
        s.feed(self._frame(), 10, 1.0, [self._det(tid=1), self._det(tid=2)])  # second person walks in
        self.assertEqual([k["t"] for k in s.result.keyframes], [0.0, 1.0])

    def test_without_tracking_cooldown_is_per_class(self):
        s = self._sel()
        s.feed(self._frame(), 0, 0.0, [self._det()])
        s.feed(self._frame(), 10, 1.0, [self._det(), self._det(box=(100, 10, 150, 50))])
        s.feed(self._frame(), 20, 2.0, [self._det("car")])
        self.assertEqual([k["new"] for k in s.result.keyframes], [["person"], ["car"]])

    def test_retriggers_only_after_away_for_cooldown(self):
        s = self._sel(cooldown_s=2.0)
        for t in (0.0, 1.0, 2.5, 4.0):  # seen continuously: one keyframe
            s.feed(self._frame(), int(t * 10), t, [self._det(tid=1)])
        s.feed(self._frame(), 70, 7.0, [self._det(tid=1)])  # away 3 s, back
        self.assertEqual([k["t"] for k in s.result.keyframes], [0.0, 7.0])

    def test_fast_keyframes_recapture_every_cooldown(self):
        s = self._sel(cooldown_s=2.0, rearm=False)  # fast keyframes: at most one per class per cooldown
        for t in (0.0, 1.0, 2.5, 4.0, 5.0):
            s.feed(self._frame(), int(t * 10), t, [self._det()])
        self.assertEqual([k["t"] for k in s.result.keyframes], [0.0, 2.5, 5.0])

    def test_zone_and_min_conf_filter(self):
        s = self._sel(zone=(0.5, 0.0, 1.0, 1.0), min_conf=0.5)
        s.feed(self._frame(), 0, 0.0, [self._det(box=(10, 10, 50, 50))])            # centre outside the zone
        s.feed(self._frame(), 1, 0.1, [self._det(box=(120, 10, 160, 50), conf=0.3)])  # too weak
        self.assertEqual(s.result.keyframes, [])
        s.feed(self._frame(), 2, 0.2, [self._det(box=(120, 10, 160, 50), conf=0.8)])
        self.assertEqual(len(s.result.keyframes), 1)

    def test_dedupe_and_max(self):
        frame = self._frame()
        s = self._sel(dedupe_hamming=6)
        s.feed(frame, 0, 0.0, [self._det(tid=1)])
        s.feed(frame.copy(), 1, 0.1, [self._det(tid=2)])  # new object, but the same picture
        self.assertEqual(len(s.result.keyframes), 1)
        s = self._sel(max_keyframes=2)
        self.assertFalse(s.feed(self._frame(), 0, 0.0, [self._det(tid=1)]))
        self.assertTrue(s.feed(self._frame(), 1, 0.1, [self._det(tid=2)]))
        self.assertTrue(s.result.stopped_at_max)

    def test_frame_size_overrides_metadata(self):
        from vision.keyframes import KeyframeParams, KeyframeSelector

        s = KeyframeSelector(KeyframeParams(zone=(0.5, 0, 1, 1), dedupe_hamming=0, save_annotated=False),
                             (0, 0), self.out)
        s.feed(self._frame(), 0, 0.0, [self._det(box=(120, 10, 160, 50))])
        self.assertEqual(s.zone_px, (100, 0, 200, 100))
        self.assertEqual(len(s.result.keyframes), 1)


@unittest.skipUnless(HAS_ML, "worker-only test (needs ultralytics)")
@override_settings(MEDIA_ROOT=TMP, UPLOAD_TMP_DIR=Path(TMP) / "tmp", CELERY_TASK_ALWAYS_EAGER=True)
class CombinedVideoAnalysisTests(TestCase):
    """One detection pass that also saves keyframes, cut-outs and look-alike groups."""

    def setUp(self):
        from assets.services import ingest_upload
        from mlmodels.tasks import register_bundled
        from projects.models import Project
        from ultralytics.utils import ASSETS

        register_bundled()
        self.user = get_user_model().objects.create_user("c", password="pw-123456!")
        project = Project.objects.create(owner=self.user, name="Combined")
        Path(TMP).mkdir(parents=True, exist_ok=True)
        out = Path(TMP) / "combined.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-loop", "1", "-i", str(Path(ASSETS) / "bus.jpg"), "-t", "3",
                        "-r", "10", "-vf", "crop=640:640:x='t*40':y=100,scale=640:640", "-pix_fmt", "yuv420p",
                        str(out)], check=True)
        self.asset = ingest_upload(project, SimpleUploadedFile("combined.mp4", out.read_bytes()), self.user)

    def test_detect_with_keyframes(self):
        from jobs.models import Crop
        from jobs.schemas import DetectKeyframes, DetectParams
        from jobs.services import create_detect_job

        kf = DetectKeyframes(min_conf=0.3, cooldown_s=10, dedupe_hamming=0, group_similar=True)
        job = create_detect_job(self.user, self.asset, DetectParams(conf=0.3, vid_stride=2, track=True, keyframes=kf))
        job.refresh_from_db()
        self.assertEqual(job.status, "done", job.error)
        self.assertNotIn("keyframes_error", job.result)
        self.assertEqual(job.result["frames_processed"], 15)
        n = job.result["n_keyframes"]
        self.assertGreaterEqual(n, 1)
        self.assertEqual(job.keyframes.count(), n)
        self.assertIn("person", job.result["keyframes_per_class"])
        kf1 = job.keyframes.order_by("number").first()
        self.assertTrue((job.output_dir / kf1.image).is_file())
        self.assertTrue((job.output_dir / kf1.annotated).is_file())
        crops = Crop.objects.filter(job=job)
        self.assertTrue(crops.exists())
        self.assertTrue(crops.exclude(track_id=None).exists(), "tracked objects keep their ID on the cut-out")
        self.assertTrue(crops.exclude(embedding=None).exists(), "grouping embeds the cut-outs")
        self.assertTrue((job.output_dir / "annotated.mp4").is_file(), "the detection outputs are unchanged")
        self.assertTrue(job.result.get("timeline"))
