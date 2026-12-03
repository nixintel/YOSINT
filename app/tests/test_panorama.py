import tempfile
from pathlib import Path
from unittest import mock

from django.contrib.auth import get_user_model
from django.http import QueryDict
from django.test import SimpleTestCase, TestCase, override_settings
from django.urls import reverse
from pydantic import ValidationError

from assets.models import MediaAsset
from assets.services import ingest_upload
from jobs.forms import panorama_params_from_post
from jobs.models import Job, Keyframe, Panorama
from jobs.schemas import MOVING_COCO, KeyframeParams, PanoramaParams, panorama_defaults
from mlmodels.models import MLModel
from projects.models import Project, ProjectMember

from .helpers import jpeg_bytes, mp4_bytes, upload

TMP = tempfile.mkdtemp()


class PanoramaParamsTests(SimpleTestCase):
    def test_defaults(self):
        p = PanoramaParams()
        self.assertEqual((p.source, p.interval_s, p.max_frames, p.stitch_mode, p.features, p.crop_borders),
                         ("video", 1.0, 30, "panorama", "sift", True))
        self.assertEqual(p.mask_classes, MOVING_COCO)
        self.assertTrue(p.mask_objects and p.mask_overlays)

    def test_validation(self):
        with self.assertRaises(ValidationError):
            PanoramaParams(start_s=10, end_s=5)
        with self.assertRaises(ValidationError):
            PanoramaParams(interval_s=0)
        with self.assertRaises(ValidationError):
            PanoramaParams(stitch_mode="sideways")
        with self.assertRaises(ValidationError):
            PanoramaParams(source="keyframes", keyframes=[1])  # needs a job and two keyframes
        self.assertEqual(PanoramaParams(end_s=0, start_s=4).end_s, 0)  # 0 = to the end
        self.assertEqual(PanoramaParams(interval_s=0.333).interval_s, 0.33)

    def test_full_form_reads_unticked_boxes(self):
        q = QueryDict(mutable=True)
        q.update({"checkboxes": "1", "start_s": "8.5", "end_s": "11.5", "interval_s": "0.25", "warp": "cylindrical",
                  "mask_classes_sent": "1"})
        q.setlist("mask_classes", ["0", "2"])
        p = panorama_params_from_post(q)
        self.assertEqual((p.start_s, p.end_s, p.interval_s, p.warp), (8.5, 11.5, 0.25, "cylindrical"))
        self.assertEqual(p.mask_classes, [0, 2])
        self.assertFalse(p.mask_objects or p.mask_overlays or p.crop_borders)

    def test_short_form_keeps_base_values(self):
        base = PanoramaParams(interval_s=0.5, mask_objects=False)
        q = QueryDict(mutable=True)
        q["stitch_mode"] = "scans"
        p = panorama_params_from_post(q, base=base)
        self.assertEqual((p.stitch_mode, p.interval_s, p.mask_objects, p.mask_overlays), ("scans", 0.5, False, True))


@override_settings(MEDIA_ROOT=TMP, UPLOAD_TMP_DIR=Path(TMP) / "tmp")
@mock.patch("jobs.tasks.run_panorama.delay", return_value=mock.Mock(id="celery-p"))
class PanoramaJobTests(TestCase):
    def setUp(self):
        User = get_user_model()
        self.alice = User.objects.create_user("alice", password="pw-123456!")
        self.bob = User.objects.create_user("bob", password="pw-123456!")
        MLModel.objects.create(name="COCO", bundled_name="yolo26n.pt", task="detect", status="ready",
                               class_names={str(i): n for i, n in enumerate(
                                   ["person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck"])})
        self.project = Project.objects.create(owner=self.alice, name="P")
        self.video = ingest_upload(self.project, upload("v.mp4", mp4_bytes(seconds=3)), self.alice)
        self.image = ingest_upload(self.project, upload("i.jpg", jpeg_bytes()), self.alice)

    def post(self, asset, **data):
        base = {"checkboxes": "1", "start_s": "0.5", "end_s": "2.5", "interval_s": "0.5", "max_frames": "20",
                "blur_reject": "0.5", "resize_long_edge": "1600", "mask_objects": "on", "mask_overlays": "on",
                "mask_conf": "0.3", "mask_padding": "0.1", "stitch_mode": "panorama", "crop_borders": "on",
                "max_output_mp": "40", "features": "sift", "match_conf": "0", "conf_thresh": "0.8", "warp": "auto",
                "wave_correct": "horiz", "seam": "gc_color", "expos_comp": "gain_blocks", "blend": "multiband",
                "blend_strength": "5", "registration_resol": "0.6", "seam_resol": "0.1"}
        base.update(data)
        return self.client.post(reverse("jobs:panorama-create", args=[asset.pk]), base)

    def test_form_creates_job(self, delay):
        self.client.force_login(self.alice)
        r = self.post(self.video)
        job = Job.objects.get()
        self.assertRedirects(r, reverse("jobs:detail", args=[job.pk]), fetch_redirect_response=False)
        self.assertEqual(job.type, "panorama")
        p = job.params
        self.assertEqual((p["start_s"], p["end_s"], p["interval_s"], p["conf_thresh"]), (0.5, 2.5, 0.5, 0.8))
        self.assertEqual(p["mask_classes"], MOVING_COCO)
        self.assertEqual(job.model.name, "COCO")
        delay.assert_called_once_with(str(job.pk))
        r = self.client.get(r.url)
        self.assertContains(r, "Panorama")
        self.assertContains(r, "job-live")

    def test_start_after_end_of_video_rejected(self, delay):
        self.client.force_login(self.alice)
        self.post(self.video, start_s="30", end_s="0")
        self.assertFalse(Job.objects.exists())

    def test_images_and_viewers_rejected(self, delay):
        self.client.force_login(self.alice)
        self.post(self.image)
        self.assertFalse(Job.objects.exists())
        ProjectMember.objects.create(project=self.project, user=self.bob, role="viewer")
        self.client.force_login(self.bob)
        self.assertEqual(self.post(self.video).status_code, 403)

    def test_mask_classes_must_exist_in_model(self, delay):
        self.client.force_login(self.alice)
        q = {"mask_classes_sent": "1", "mask_classes": ["42"]}
        self.post(self.video, **q)
        self.assertFalse(Job.objects.exists())
        self.post(self.video, mask_objects="", **q)  # not masking: the class list doesn't matter
        self.assertTrue(Job.objects.exists())

    def test_asset_page_has_panorama_tab(self, delay):
        self.client.force_login(self.alice)
        r = self.client.get(reverse("assets:detail", args=[self.video.pk]) + "?tab=panorama")
        self.assertContains(r, "Make panorama")
        self.assertContains(r, 'name="interval_s"')
        self.assertContains(r, 'data-selected="0,1,2,3,5,7"')

    def test_run_again_prefills_settings(self, delay):
        self.client.force_login(self.alice)
        self.post(self.video, interval_s="0.35", warp="plane")
        job = Job.objects.get()
        r = self.client.get(reverse("assets:detail", args=[self.video.pk]) + f"?tab=panorama&from={job.pk}")
        self.assertContains(r, "Settings copied from an earlier run")
        self.assertContains(r, 'name="interval_s" min="0.05" max="60" step="0.05" value="0.35"')
        self.assertContains(r, '<option value="plane" selected>')
        r = self.client.get(reverse("assets:detail", args=[self.video.pk]) + "?from=not-a-uuid")
        self.assertEqual(r.status_code, 200)

    def test_stitch_selected_keyframes(self, delay):
        kjob = Job.objects.create(project=self.project, asset=self.video, type="keyframes", status="done",
                                  params=KeyframeParams().model_dump(mode="json"), result={"n_keyframes": 3})
        for n in (1, 2, 3):
            Keyframe.objects.create(job=kjob, number=n, frame_idx=n, t_s=n * 0.5, image=f"keyframes/kf{n:04d}.jpg")
        self.client.force_login(self.alice)
        page = self.client.get(reverse("jobs:detail", args=[kjob.pk]))
        self.assertContains(page, "Stitch selected into a panorama")
        url = reverse("jobs:panorama-from-keyframes", args=[kjob.pk])
        self.client.post(url, {"keyframes": ["1"], "stitch_mode": "panorama"})
        self.assertEqual(Job.objects.filter(type="panorama").count(), 0, "one keyframe is not enough")
        r = self.client.post(url, {"keyframes": ["3", "1", "99"], "stitch_mode": "scans"})
        job = Job.objects.get(type="panorama")
        self.assertRedirects(r, reverse("jobs:detail", args=[job.pk]), fetch_redirect_response=False)
        self.assertEqual((job.params["source"], job.params["keyframes"], job.params["stitch_mode"]),
                         ("keyframes", [1, 3], "scans"))
        self.assertEqual(job.params["keyframe_job_id"], str(kjob.pk))

    def test_api_start(self, delay):
        self.client.force_login(self.alice)
        r = self.client.post("/api/jobs/panorama", {"asset_id": str(self.video.pk), "params": {"interval_s": 0.5}},
                             content_type="application/json")
        self.assertEqual(r.status_code, 201, r.content)
        self.assertEqual(r.json()["params"]["interval_s"], 0.5)
        r = self.client.post("/api/jobs/panorama", {"asset_id": str(self.image.pk)}, content_type="application/json")
        self.assertEqual(r.status_code, 400)


@override_settings(MEDIA_ROOT=TMP, UPLOAD_TMP_DIR=Path(TMP) / "tmp")
class PanoramaResultsTests(TestCase):
    """A finished panorama job, built by hand (the stitching itself is tested in test_vision_worker)."""

    def setUp(self):
        User = get_user_model()
        self.alice = User.objects.create_user("alice", password="pw-123456!")
        self.bob = User.objects.create_user("bob", password="pw-123456!")
        self.project = Project.objects.create(owner=self.alice, name="P")
        self.video = ingest_upload(self.project, upload("street.mp4", mp4_bytes(seconds=2)), self.alice)
        frames = [{"n": 1, "t": 0.0, "frame_idx": 0, "sharpness": 900.0, "status": "used", "masked_frac": 0.2},
                  {"n": 2, "t": 0.5, "frame_idx": 5, "sharpness": 100.0, "status": "blurry", "masked_frac": 0.0},
                  {"n": 3, "t": 1.0, "frame_idx": 10, "sharpness": 950.0, "status": "used", "masked_frac": 0.1}]
        self.job = Job.objects.create(project=self.project, asset=self.video, type="panorama", status="done",
                                      params=PanoramaParams().model_dump(mode="json"),
                                      result={"width": 300, "height": 100, "n_frames_read": 3, "n_frames_used": 2,
                                              "cropped": True, "crop_kept": 0.8, "output_scale": 1.0,
                                              "overlay_masked": 0.02, "warnings": ["1 frame was left out."],
                                              "frames": frames})
        out = self.job.output_dir
        (out / "frames").mkdir(parents=True)
        (out / "panorama.jpg").write_bytes(jpeg_bytes(300, 100))
        for f in frames:
            (out / f"frames/f{f['n']:03d}.jpg").write_bytes(jpeg_bytes(32, 18))
        self.pano = Panorama.objects.create(job=self.job, image="panorama.jpg", width=300, height=100, n_frames=2)

    def test_page_shows_image_frames_and_notes(self):
        self.client.force_login(self.alice)
        r = self.client.get(reverse("jobs:detail", args=[self.job.pk]))
        self.assertContains(r, "300 × 100 px")
        self.assertContains(r, "too blurry")
        self.assertContains(r, "1 frame was left out.")
        self.assertContains(r, reverse("jobs:file", args=[self.job.pk, "frames/f002.jpg"]))
        self.assertContains(r, "Add to project as image")

    def test_files_served_and_locked_down(self):
        self.client.force_login(self.alice)
        for rel in ("panorama.jpg", "frames/f001.jpg"):
            self.assertEqual(self.client.get(reverse("jobs:file", args=[self.job.pk, rel])).status_code, 200)
        for rel in ("../panorama.jpg", "frames/f1.jpg", "panorama.png"):
            self.assertEqual(self.client.get(f"/jobs/{self.job.pk}/file/{rel}").status_code, 404)
        self.client.force_login(self.bob)
        self.assertEqual(self.client.get(reverse("jobs:file", args=[self.job.pk, "panorama.jpg"])).status_code, 404)

    def test_save_as_project_image_once(self):
        self.client.force_login(self.alice)
        url = reverse("jobs:panorama-save-asset", args=[self.job.pk])
        r = self.client.post(url)
        asset = MediaAsset.objects.get(original_name="street_panorama_1.jpg")
        self.assertRedirects(r, reverse("assets:detail", args=[asset.pk]), fetch_redirect_response=False)
        self.assertEqual((asset.kind, asset.width, asset.height), ("image", 300, 100))
        self.assertIn(self.video.sha256, asset.notes)
        self.client.post(url)  # a second click opens the same image instead of copying again
        self.assertEqual(MediaAsset.objects.filter(original_name__startswith="street_panorama").count(), 1)

    def test_viewer_cannot_save_as_image(self):
        ProjectMember.objects.create(project=self.project, user=self.bob, role="viewer")
        self.client.force_login(self.bob)
        self.assertEqual(self.client.post(reverse("jobs:panorama-save-asset", args=[self.job.pk])).status_code, 403)

    def test_failed_job_shows_hint_and_frames(self):
        self.job.status = "failed"
        self.job.error = "No two frames overlapped enough to be joined."
        self.job.result = {"hint": "Use a shorter interval.", "frames": self.job.result["frames"]}
        self.job.save()
        self.pano.delete()
        self.client.force_login(self.alice)
        r = self.client.get(reverse("jobs:detail", args=[self.job.pk]))
        self.assertContains(r, "No two frames overlapped")
        self.assertContains(r, "Use a shorter interval.")
        self.assertContains(r, "too blurry")
        self.assertNotContains(r, "Add to project as image")

    def test_api(self):
        self.client.force_login(self.alice)
        r = self.client.get(f"/api/jobs/{self.job.pk}/panorama").json()
        self.assertEqual((r["width"], r["height"], len(r["frames"])), (300, 100, 3))
        self.assertTrue(r["image"].endswith("/file/panorama.jpg"))


@override_settings(MEDIA_ROOT=TMP)
class PanoramaDefaultsTests(TestCase):
    def test_staff_can_save_panorama_defaults(self):
        admin = get_user_model().objects.create_user("root", password="pw-123456!", is_staff=True)
        self.client.force_login(admin)
        r = self.client.get(reverse("sitesettings:edit"))
        self.assertContains(r, "Panorama defaults")
        self.client.post(reverse("sitesettings:edit"), {
            "section": "panorama", "checkboxes": "1", "interval_s": "0.5", "stitch_mode": "scans",
            "mask_overlays": "on", "crop_borders": "on"})
        d = panorama_defaults()
        self.assertEqual((d.interval_s, d.stitch_mode, d.mask_objects, d.mask_overlays), (0.5, "scans", False, True))
        self.assertEqual(d.mask_classes, MOVING_COCO, "class lists are model-specific and not stored")
