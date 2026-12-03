import json
import tempfile
from pathlib import Path
from unittest import mock

from django.conf import settings
from django.contrib.auth import get_user_model
from django.http import QueryDict
from django.test import SimpleTestCase, TestCase, override_settings
from django.urls import reverse
from pydantic import ValidationError

from assets.services import ingest_upload
from jobs.forms import satellite_params_from_post
from jobs.models import Detection, Job
from jobs.schemas import SatelliteParams, satellite_defaults
from mlmodels.models import MLModel
from projects.models import Project, ProjectMember
from sitesettings.models import SiteSettings
from vision import geo

from .helpers import geotiff_bytes, jpeg_bytes, mp4_bytes, upload

TMP = tempfile.mkdtemp()
DOTA = ["plane", "ship", "storage tank", "baseball diamond", "tennis court", "basketball court",
        "ground track field", "harbor", "bridge", "large vehicle", "small vehicle", "helicopter", "roundabout",
        "soccer ball field", "swimming pool"]


class SatelliteParamsTests(SimpleTestCase):
    def test_defaults(self):
        p = SatelliteParams()
        self.assertEqual((p.conf, p.iou, p.imgsz, p.tiling, p.tile_size, p.tile_overlap, p.full_image_pass, p.gsd_m),
                         (0.25, 0.5, 1024, True, 1024, 0.2, True, 0.0))

    def test_validation_and_snapping(self):
        p = SatelliteParams(imgsz=1500, tile_size=700, tile_overlap=0.333, gsd_m=0.123456)
        self.assertEqual((p.imgsz, p.tile_size, p.tile_overlap, p.gsd_m), (1504, 704, 0.33, 0.1235))
        self.assertEqual(SatelliteParams(imgsz=2048).imgsz, 2048)
        for bad in (dict(imgsz=4000), dict(tile_overlap=0.6), dict(iou=0), dict(bands=[1, 2]), dict(bands=[0, 1, 2]),
                    dict(conf=1.5), dict(unknown=1)):
            with self.assertRaises(ValidationError, msg=bad):
                SatelliteParams(**bad)
        self.assertEqual(SatelliteParams(bands=[4]).bands, [4])

    def test_form_parsing(self):
        q = QueryDict(mutable=True)
        q.update({"conf": "0.4", "tile_size": "512", "tile_overlap": "0.25", "bands": "3, 2, 1", "gsd_m": "0.3",
                  "tiling": "on"})
        q.setlist("classes", ["1", "9"])
        p = satellite_params_from_post(q)
        self.assertEqual((p.conf, p.tile_size, p.tile_overlap, p.bands, p.gsd_m, p.classes),
                         (0.4, 512, 0.25, [3, 2, 1], 0.3, [1, 9]))
        self.assertTrue(p.tiling)
        self.assertFalse(p.full_image_pass)  # unticked box
        self.assertFalse(p.rotation_passes)
        q["rotation_passes"] = "on"
        self.assertTrue(satellite_params_from_post(q).rotation_passes)
        q["bands"] = "red,green"
        with self.assertRaises(ValidationError):
            satellite_params_from_post(q)


class GeoHelperTests(SimpleTestCase):
    def test_georeferenced_tiff(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "g.tif"
            p.write_bytes(geotiff_bytes(w=400, h=200, res=0.5))
            info = geo.georef_info(p)
            self.assertEqual((info["epsg"], info["width"], info["height"]), (32630, 400, 200))
            self.assertIn("UTM zone 30N", info["crs_name"])
            self.assertAlmostEqual(info["gsd_m"], 0.5, delta=0.01)
            w, s, e, n = info["bounds_lonlat"]
            self.assertTrue(-2 < w < e < -1 and 50 < s < n < 51)
            lon, lat = geo.pixels_to_lonlat(info, [0, 400], [0, 0])
            self.assertAlmostEqual(geo.haversine_m(lon[0], lat[0], lon[1], lat[1]), 200, delta=1)  # 400 px × 0.5 m
            rgb = geo.read_rgb(p, None, 100)
            self.assertEqual((rgb.shape, str(rgb.dtype)), ((50, 100, 3), "uint8"))

    def test_plain_and_16bit_tiffs(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "plain.tif"
            p.write_bytes(geotiff_bytes(georef=False))
            self.assertIsNone(geo.georef_info(p))
            q = Path(d) / "16.tif"
            q.write_bytes(geotiff_bytes(bands=4, dtype="uint16"))
            rgb = geo.read_rgb(q, [3, 2, 1])
            self.assertEqual(str(rgb.dtype), "uint8")
            self.assertGreater(rgb.max(), 200)  # stretched to the full range
            self.assertEqual(geo.pick_bands(1, None), [1, 1, 1])
            self.assertEqual(geo.pick_bands(4, [9, 9, 9]), [1, 2, 3])  # out of range: fall back

    def test_geojson(self):
        dets = [{"id": 1, "class_name": "ship", "class_id": 1, "conf": 0.9, "lon": -1.5, "lat": 50.9,
                 "geo_polygon": [[-1.5, 50.9], [-1.49, 50.9], [-1.49, 50.91], [-1.5, 50.91]]},
                {"id": 2, "class_name": "ship", "class_id": 1, "conf": 0.5, "geo_polygon": None}]
        g = geo.geojson(dets, {"job_id": "x"})
        self.assertEqual(g["type"], "FeatureCollection")
        self.assertEqual(len(g["features"]), 1)
        ring = g["features"][0]["geometry"]["coordinates"][0]
        self.assertEqual(ring[0], ring[-1])  # closed ring
        self.assertEqual(g["features"][0]["properties"]["class_name"], "ship")


@override_settings(MEDIA_ROOT=TMP, UPLOAD_TMP_DIR=Path(TMP) / "tmp")
class TiffUploadTests(TestCase):
    def setUp(self):
        self.user = get_user_model().objects.create_user("u", password="pw-123456!")
        self.project = Project.objects.create(owner=self.user, name="P")

    def test_geotiff_upload_records_georeferencing_and_preview(self):
        a = ingest_upload(self.project, upload("scene.tif", geotiff_bytes(w=3000, h=500)), self.user)
        self.assertEqual((a.kind, a.width, a.height), ("image", 3000, 500))
        self.assertEqual(a.geo["epsg"], 32630)
        self.assertEqual(a.metadata["raster"]["bands"], 3)
        self.assertTrue(a.has_preview)
        prev = Path(settings.MEDIA_ROOT) / a.preview_rel
        self.assertTrue(prev.is_file())
        from PIL import Image

        with Image.open(prev) as im:
            self.assertEqual(max(im.size), 2048)
        self.client.force_login(self.user)
        r = self.client.get(reverse("assets:preview", args=[a.pk]))
        self.assertEqual((r.status_code, r["Content-Type"]), (200, "image/jpeg"))
        r = self.client.get(reverse("assets:detail", args=[a.pk]))
        self.assertContains(r, "Preview, reduced to 2048 px")
        r = self.client.get(reverse("projects:detail", args=[self.project.pk]))
        self.assertContains(r, reverse("assets:preview", args=[a.pk]))
        from assets.services import delete_asset

        delete_asset(a)
        self.assertFalse(prev.exists())

    def test_16bit_multiband_tiff_accepted(self):
        a = ingest_upload(self.project, upload("ms.tiff", geotiff_bytes(bands=4, dtype="uint16", georef=False)),
                          self.user)
        self.assertIsNone(a.geo)
        self.assertEqual(a.metadata["raster"]["dtype"], "uint16")
        self.assertTrue(a.has_preview)

    def test_broken_tiff_rejected(self):
        from assets.validation import UploadRejected

        data = geotiff_bytes()
        with self.assertRaises(UploadRejected):
            ingest_upload(self.project, upload("bad.tif", data[: len(data) // 3]), self.user)

    def test_preview_needs_access(self):
        a = ingest_upload(self.project, upload("scene.tif", geotiff_bytes()), self.user)
        other = get_user_model().objects.create_user("o", password="pw-123456!")
        self.client.force_login(other)
        self.assertEqual(self.client.get(reverse("assets:preview", args=[a.pk])).status_code, 404)


def _models():
    obb = MLModel.objects.create(name="DOTA OBB", bundled_name="yolo26n-obb.pt", task="obb", status="ready",
                                 class_names={str(i): n for i, n in enumerate(DOTA)})
    coco = MLModel.objects.create(name="COCO", bundled_name="yolo26n.pt", task="detect", status="ready",
                                  class_names={"0": "person", "2": "car"})
    return obb, coco


@override_settings(MEDIA_ROOT=TMP, UPLOAD_TMP_DIR=Path(TMP) / "tmp")
@mock.patch("jobs.tasks.run_satellite.delay", return_value=mock.Mock(id="celery-s"))
class SatelliteJobTests(TestCase):
    def setUp(self):
        User = get_user_model()
        self.alice = User.objects.create_user("alice", password="pw-123456!")
        self.bob = User.objects.create_user("bob", password="pw-123456!")
        self.obb, self.coco = _models()
        self.project = Project.objects.create(owner=self.alice, name="P")
        self.tif = ingest_upload(self.project, upload("scene.tif", geotiff_bytes()), self.alice)
        self.jpg = ingest_upload(self.project, upload("a.jpg", jpeg_bytes(800, 600)), self.alice)
        self.video = ingest_upload(self.project, upload("v.mp4", mp4_bytes()), self.alice)

    def form(self, **data):
        base = {"conf": "0.3", "iou": "0.5", "imgsz": "1024", "tiling": "on", "full_image_pass": "on",
                "tile_size": "1024", "tile_overlap": "0.2", "bands": "", "gsd_m": "0"}
        base.update(data)
        return base

    def test_asset_page_tab_and_create(self, delay):
        self.client.force_login(self.alice)
        r = self.client.get(reverse("assets:detail", args=[self.tif.pk]) + "?tab=satellite")
        self.assertContains(r, "Satellite / large image")
        self.assertContains(r, "Georeferenced")
        self.assertContains(r, f'<option value="{self.obb.pk}" selected>')
        r = self.client.get(reverse("assets:detail", args=[self.jpg.pk]))
        self.assertContains(r, "Not georeferenced")
        r = self.client.get(reverse("assets:detail", args=[self.video.pk]))
        self.assertNotContains(r, 'data-tab="satellite"')

        r = self.client.post(reverse("jobs:satellite-create", args=[self.tif.pk]), self.form(classes=["1", "7"]))
        job = Job.objects.get()
        self.assertRedirects(r, reverse("jobs:detail", args=[job.pk]), fetch_redirect_response=False)
        self.assertEqual((job.type, job.model, job.params["conf"], job.params["classes"]),
                         ("satellite", self.obb, 0.3, [1, 7]))
        delay.assert_called_once_with(str(job.pk))
        r = self.client.get(r.url)
        self.assertContains(r, "job-live")

    def test_detect_models_allowed_bad_classes_and_videos_rejected(self, delay):
        self.client.force_login(self.alice)
        self.client.post(reverse("jobs:satellite-create", args=[self.jpg.pk]), self.form(model_id=str(self.coco.pk)))
        self.assertEqual(Job.objects.get().model, self.coco)
        self.client.post(reverse("jobs:satellite-create", args=[self.jpg.pk]), self.form(classes=["99"]))
        self.client.post(reverse("jobs:satellite-create", args=[self.video.pk]), self.form())
        self.assertEqual(Job.objects.count(), 1)

    def test_viewers_cannot_run(self, delay):
        ProjectMember.objects.create(project=self.project, user=self.bob, role="viewer")
        self.client.force_login(self.bob)
        r = self.client.post(reverse("jobs:satellite-create", args=[self.tif.pk]), self.form())
        self.assertEqual(r.status_code, 403)
        r = self.client.get(reverse("jobs:satellite-batch", args=[self.project.pk]), {"asset": [self.tif.pk]})
        self.assertEqual(r.status_code, 403)

    def test_batch(self, delay):
        self.client.force_login(self.alice)
        url = reverse("jobs:satellite-batch", args=[self.project.pk])
        r = self.client.get(reverse("projects:detail", args=[self.project.pk]))
        self.assertContains(r, 'name="asset" value="%s"' % self.tif.pk)
        self.assertNotContains(r, 'name="asset" value="%s"' % self.video.pk)
        r = self.client.get(url, {"asset": [self.tif.pk, self.jpg.pk, self.video.pk, "junk"]})
        self.assertContains(r, "2 images")  # the video and junk id are ignored
        self.assertContains(r, "Analyse 2 images")
        self.assertContains(r, "Settings for all 2 images")
        # per-model sizes for the form to re-tune itself: OBB trained at 1024, COCO at 640
        info = r.context["sat_model_info"]
        sizes = {MLModel.objects.get(pk=k).task: v["imgsz"] for k, v in info.items()}
        self.assertEqual(sizes.get("obb"), 1024)
        self.assertEqual(sizes.get("detect"), 640)
        self.assertContains(r, 'id="sat-model-info"')
        r = self.client.post(url + f"?asset={self.tif.pk}&asset={self.jpg.pk}",
                             self.form(asset=[str(self.tif.pk), str(self.jpg.pk)], conf="0.45"))
        jobs = list(Job.objects.filter(type="satellite"))
        self.assertEqual(len(jobs), 2)
        self.assertEqual(delay.call_count, 2)
        batch = jobs[0].batch
        self.assertIsNotNone(batch)
        self.assertEqual({j.batch for j in jobs}, {batch})
        self.assertRedirects(r, reverse("jobs:batch", args=[batch]), fetch_redirect_response=False)

        # the batch page: every run with live status, and "run all again with changes" once they finish
        r = self.client.get(r.url)
        self.assertContains(r, "Satellite batch · 2 images")
        self.assertContains(r, "data-reload-when-done")
        self.assertContains(r, f'data-job="{jobs[0].pk}" data-active')
        self.assertNotContains(r, "Run all again with changes")
        Job.objects.update(status="done", result={"classes": [{"class_name": "plane", "detections": 3}],
                                                  "total_detections": 3})
        r = self.client.get(reverse("jobs:batch", args=[batch]))
        self.assertContains(r, "plane · 6")  # total across both images
        rerun = r.context["rerun_url"]
        self.assertIn(f"from=", rerun)
        r = self.client.get(rerun)
        self.assertContains(r, "Settings copied from an earlier batch")
        self.assertContains(r, 'name="conf" min="0" max="1" step="0.01" value="0.45"')
        # single-image runs from the asset page have no batch
        self.client.post(reverse("jobs:satellite-create", args=[self.jpg.pk]), self.form())
        self.assertIsNone(Job.objects.latest("created_at").batch)
        # the project page polls unfinished runs
        r = self.client.get(reverse("projects:detail", args=[self.project.pk]))
        self.assertContains(r, "js/jobstatus")
        self.assertContains(r, reverse("jobs:batch", args=[batch]))
        # other users can't see the batch
        self.client.force_login(self.bob)
        self.assertEqual(self.client.get(reverse("jobs:batch", args=[batch])).status_code, 404)

    def test_batch_limit(self, delay):
        s = SiteSettings.load()
        s.max_satellite_images = 1
        s.save()
        self.client.force_login(self.alice)
        url = reverse("jobs:satellite-batch", args=[self.project.pk])
        r = self.client.get(url, {"asset": [self.tif.pk, self.jpg.pk]})
        self.assertContains(r, "Too many")
        self.client.post(url, self.form(asset=[str(self.tif.pk), str(self.jpg.pk)]))
        self.assertFalse(Job.objects.exists())
        r = self.client.get(url)
        self.assertRedirects(r, reverse("projects:detail", args=[self.project.pk]), fetch_redirect_response=False)

    def test_api(self, delay):
        self.client.force_login(self.alice)
        r = self.client.post("/api/jobs/satellite", json.dumps({"asset_ids": [str(self.tif.pk), str(self.jpg.pk)],
                                                                "params": {"conf": 0.4, "tile_size": 512}}),
                             content_type="application/json")
        self.assertEqual(r.status_code, 201, r.content)
        self.assertEqual(len(r.json()), 2)
        self.assertEqual(r.json()[0]["params"]["tile_size"], 512)
        r = self.client.post("/api/jobs/satellite", json.dumps({"asset_ids": [str(self.video.pk)]}),
                             content_type="application/json")
        self.assertEqual(r.status_code, 400)

    def test_run_again_prefills(self, delay):
        self.client.force_login(self.alice)
        self.client.post(reverse("jobs:satellite-create", args=[self.jpg.pk]), self.form(tile_size="640", gsd_m="0.3"))
        job = Job.objects.get()
        r = self.client.get(reverse("assets:detail", args=[self.jpg.pk]) + f"?tab=satellite&from={job.pk}")
        self.assertContains(r, "Settings copied from an earlier run")
        self.assertContains(r, 'name="tile_size" min="256" max="4096" step="32" value="640"')
        self.assertContains(r, 'name="gsd_m" min="0" max="1000" step="0.0001" value="0.3"')


@override_settings(MEDIA_ROOT=TMP, UPLOAD_TMP_DIR=Path(TMP) / "tmp")
class SatelliteResultsTests(TestCase):
    """A finished run built by hand (the worker-side test runs the real model)."""

    def setUp(self):
        self.user = get_user_model().objects.create_user("r", password="pw-123456!")
        self.obb, _ = _models()
        self.project = Project.objects.create(owner=self.user, name="P")
        self.asset = ingest_upload(self.project, upload("scene.tif", geotiff_bytes()), self.user)
        geo_info = self.asset.geo
        self.job = Job.objects.create(
            project=self.project, asset=self.asset, model=self.obb, type="satellite", status="done",
            params=SatelliteParams().model_dump(mode="json"), model_snapshot={"name": "DOTA OBB", "sha256": "abc"},
            result={"classes": [{"class_name": "ship", "class_id": 1, "detections": 2, "max_conf": 0.9}],
                    "total_detections": 2, "width": 600, "height": 400, "geo": geo_info, "gsd_m": 0.5,
                    "gsd_source": "geotiff", "tiles": 0, "tile_grid": [1, 1], "raw_detections": 2, "merged_away": 0,
                    "model_task": "obb", "warnings": ["A note"], "outputs": {"view": "view.jpg",
                                                                            "annotated": "annotated.jpg"}})
        poly = [[100, 50], [200, 50], [200, 90], [100, 90]]
        for conf, lon in ((0.9, -1.59), (0.6, None)):
            Detection.objects.create(job=self.job, class_id=1, class_name="ship", conf=conf, x1=100, y1=50, x2=200,
                                     y2=90, polygon=poly, angle=0.0, lon=lon, lat=50.9 if lon else None,
                                     geo_polygon=[[-1.59, 50.9], [-1.588, 50.9], [-1.588, 50.901], [-1.59, 50.901]]
                                     if lon else None, length_m=50.0 if lon else None, width_m=20.0 if lon else None)
        self.job.output_dir.mkdir(parents=True, exist_ok=True)
        (self.job.output_dir / "view.jpg").write_bytes(jpeg_bytes(600, 400))
        (self.job.output_dir / "annotated.jpg").write_bytes(jpeg_bytes(600, 400))
        self.client.force_login(self.user)

    def _with_crops(self):
        from vision.cropbox import crop_rel

        (self.job.output_dir / "crops").mkdir(exist_ok=True)
        for d in self.job.detections.all():
            (self.job.output_dir / crop_rel(d.pk)).write_bytes(jpeg_bytes(130, 70))
        self.job.result = {**self.job.result, "crops": 2}
        self.job.save()

    def _zip(self, url):
        import io
        import zipfile

        r = self.client.get(url)
        self.assertEqual(r.status_code, 200)
        return zipfile.ZipFile(io.BytesIO(b"".join(r.streaming_content)))

    def test_cutouts(self):
        r = self.client.get(reverse("jobs:detail", args=[self.job.pk]))
        self.assertContains(r, "made before cut-outs existed")
        self.assertNotContains(r, reverse("jobs:cutouts-zip", args=[self.job.pk]))
        self.assertEqual(self.client.get(reverse("jobs:cutouts-zip", args=[self.job.pk])).status_code, 404)

        self._with_crops()
        d = self.job.detections.order_by("-conf").first()
        r = self.client.get(reverse("jobs:detail", args=[self.job.pk]) + "?view=cutouts")
        self.assertContains(r, "cutout-grid")
        self.assertContains(r, reverse("jobs:file", args=[self.job.pk, f"crops/d{d.pk}.jpg"]))
        self.assertEqual(self.client.get(reverse("jobs:file", args=[self.job.pk, f"crops/d{d.pk}.jpg"])).status_code, 200)

        z = self._zip(reverse("jobs:cutouts-zip", args=[self.job.pk]))
        names = sorted(z.namelist())
        self.assertEqual(names, ["cutouts.csv", "manifest.json", "ship/scene_0001_ship_0.90.jpg",
                                 "ship/scene_0002_ship_0.60.jpg"])
        m = json.loads(z.read("manifest.json"))
        self.assertEqual(m["runs"][0]["image_sha256"], self.asset.sha256)
        first = m["cutouts"][0]
        self.assertEqual((first["detection_id"], first["length_m"], first["lat"]), (d.pk, 50.0, 50.9))
        self.assertEqual((first["crop_x0"], first["crop_y0"], first["crop_x1"], first["crop_y1"]), (85, 35, 215, 105))
        self.assertIn("crop_x0", z.read("cutouts.csv").decode().splitlines()[0])

    def test_batch_cutouts(self):
        import uuid

        self._with_crops()
        other = ingest_upload(self.project, upload("second scene.tif", geotiff_bytes()), self.user)
        job2 = Job.objects.create(project=self.project, asset=other, model=self.obb, type="satellite", status="done",
                                  params=self.job.params, result={**self.job.result, "crops": 0})
        batch = uuid.uuid4()
        Job.objects.filter(pk__in=[self.job.pk, job2.pk]).update(batch=batch)
        r = self.client.get(reverse("jobs:batch", args=[batch]))
        self.assertContains(r, "Download all cut-outs")
        z = self._zip(reverse("jobs:batch-cutouts-zip", args=[batch]))
        self.assertIn("scene/ship/scene_0001_ship_0.90.jpg", z.namelist())
        self.assertEqual(len(json.loads(z.read("manifest.json"))["runs"]), 1)  # the run without cut-outs is skipped
        self.client.force_login(get_user_model().objects.create_user("x", password="pw-123456!"))
        self.assertEqual(self.client.get(reverse("jobs:batch-cutouts-zip", args=[batch])).status_code, 404)

    def test_detail_page(self):
        r = self.client.get(reverse("jobs:detail", args=[self.job.pk]))
        self.assertContains(r, "data-sat-viewer")
        self.assertContains(r, "UTM zone 30N")
        self.assertContains(r, "50.0 × 20.0")
        self.assertContains(r, "100 × 40")  # pixel size when there is no size in metres
        self.assertContains(r, "A note")
        self.assertContains(r, reverse("jobs:geojson", args=[self.job.pk]))
        self.assertContains(r, 'id="sat-overlay"')
        r = self.client.get(reverse("jobs:output", args=[self.job.pk, "view"]))
        self.assertEqual(r.status_code, 200)

    def test_exports(self):
        r = self.client.get(reverse("jobs:geojson", args=[self.job.pk]))
        self.assertEqual(r["Content-Type"], "application/geo+json")
        g = json.loads(r.content)
        self.assertEqual(len(g["features"]), 1)
        self.assertEqual(g["properties"]["asset_sha256"], self.asset.sha256)
        csv_text = b"".join(self.client.get(reverse("jobs:export", args=[self.job.pk, "csv"])).streaming_content).decode()
        self.assertIn("length_m", csv_text.splitlines()[0])
        self.assertIn("100 50;200 50;200 90;100 90", csv_text)
        r = self.client.get(reverse("jobs:export", args=[self.job.pk, "json"]))
        self.assertEqual(json.loads(r.content)["detections"][0]["polygon"][0], [100, 50])
        r = self.client.get(f"/api/jobs/{self.job.pk}/satellite?limit=1")
        self.assertEqual(r.json()[0]["length_m"], 50.0)
        r = self.client.get(f"/api/jobs/{self.job.pk}/geojson")
        self.assertEqual(r.json()["type"], "FeatureCollection")

    def test_no_geojson_without_georeferencing(self):
        self.job.result = {**self.job.result, "geo": None}
        self.job.save()
        self.assertEqual(self.client.get(reverse("jobs:geojson", args=[self.job.pk])).status_code, 404)
        self.assertEqual(self.client.get(f"/api/jobs/{self.job.pk}/geojson").status_code, 404)
        r = self.client.get(reverse("jobs:detail", args=[self.job.pk]))
        self.assertNotContains(r, reverse("jobs:geojson", args=[self.job.pk]))


class SatelliteDefaultsTests(TestCase):
    def test_staff_can_save_defaults(self):
        _models()
        admin = get_user_model().objects.create_user("admin", password="pw-123456!", is_staff=True)
        self.client.force_login(admin)
        r = self.client.get(reverse("sitesettings:edit"))
        self.assertContains(r, "Satellite / large-image defaults")
        self.assertNotContains(r, 'name="gsd_m"')
        self.client.post(reverse("sitesettings:edit"), {"section": "satellite", "conf": "0.35", "iou": "0.4",
                                                        "imgsz": "1024", "tiling": "on", "tile_size": "768",
                                                        "tile_overlap": "0.25"})
        d = satellite_defaults()
        self.assertEqual((d.conf, d.iou, d.tile_size, d.tile_overlap, d.full_image_pass), (0.35, 0.4, 768, 0.25, False))
        self.assertNotIn("gsd_m", SiteSettings.load().job_defaults["satellite"])
