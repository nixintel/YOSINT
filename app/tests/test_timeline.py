import tempfile
from pathlib import Path

from django.contrib.auth import get_user_model
from django.test import SimpleTestCase, TestCase, override_settings
from django.urls import reverse

from assets.services import ingest_upload
from jobs.models import Detection, Job
from jobs.schemas import TimelineParams
from jobs.timeline import compute_and_store_timeline
from projects.models import Project, ProjectMember
from vision.timeline import TimelineParams as P
from vision.timeline import best_detections_per_track, build_timeline

from .helpers import mp4_bytes, upload

FPS = 10.0


def det(t, track=None, cls="person", cid=0, box=(100, 100, 150, 200), conf=0.8):
    return {"t_s": round(t, 3), "frame_idx": int(round(t * FPS)), "class_id": cid, "class_name": cls,
            "conf": conf, "bbox": list(box), "track_id": track}


def run(dets, tracked=True, duration=10.0, stride=1, **kw):
    return build_timeline(dets, duration_s=duration, fps=FPS, frame_w=1000, frame_h=1000, vid_stride=stride,
                          tracked=tracked, params=P(**kw))


def span(t0, t1, **kw):
    return [det(t0 + i / FPS, **kw) for i in range(int(round((t1 - t0) * FPS)) + 1)]


class TimelineLogicTests(SimpleTestCase):
    def test_split_track_is_stitched_into_one_object(self):
        # Tracker lost the person at 2.0 s and re-acquired them nearby at 2.6 s with a new ID.
        dets = span(0, 2, track=1) + span(2.6, 4, track=7, box=(110, 100, 160, 200))
        tl = run(dets)
        self.assertEqual(len(tl["objects"]), 1)
        o = tl["objects"][0]
        self.assertEqual(o["raw_track_ids"], [1, 7])
        self.assertEqual(len(o["segments"]), 1, "0.6 s gap < 1 s merge gap: one continuous segment")
        self.assertEqual(tl["classes"][0]["objects"], 1)

    def test_stitching_can_be_disabled(self):
        dets = span(0, 2, track=1) + span(2.6, 4, track=7)
        self.assertEqual(len(run(dets, stitch=False)["objects"]), 2)

    def test_far_away_or_late_tracks_are_not_stitched(self):
        far = span(0, 2, track=1) + span(2.5, 4, track=2, box=(800, 800, 850, 900))
        self.assertEqual(len(run(far)["objects"]), 2)
        late = span(0, 2, track=1) + span(6, 8, track=2)
        self.assertEqual(len(run(late)["objects"]), 2)

    def test_different_classes_never_stitched(self):
        dets = span(0, 2, track=1) + span(2.3, 4, track=2, cls="dog", cid=16)
        self.assertEqual(len(run(dets)["objects"]), 2)

    def test_gaps_split_segments_by_merge_gap(self):
        dets = span(0, 1, track=1) + span(3, 4, track=1)
        self.assertEqual(len(run(dets, merge_gap_s=1.0)["objects"][0]["segments"]), 2)
        self.assertEqual(len(run(dets, merge_gap_s=3.0)["objects"][0]["segments"]), 1)

    def test_stride_never_causes_splits(self):
        # Analysing every 5th frame at 10 fps = a detection every 0.5 s; merge gap 0.1 must not split it.
        dets = [det(i * 0.5, track=1) for i in range(10)]
        self.assertEqual(len(run(dets, stride=5, merge_gap_s=0.1)["objects"][0]["segments"]), 1)

    def test_short_glimpses_dropped(self):
        dets = span(0, 3, track=1) + [det(5.0, track=2, box=(500, 500, 550, 600))]
        tl = run(dets, min_duration_s=0.5)
        self.assertEqual(len(tl["objects"]), 1)
        self.assertEqual(len(run(dets, min_duration_s=0)["objects"]), 2)

    def test_untracked_gives_one_presence_row_per_class(self):
        dets = span(0, 2, cls="car", cid=2) + span(1, 3, cls="person")
        tl = run(dets, tracked=False)
        self.assertEqual(sorted(o["class_name"] for o in tl["objects"]), ["car", "person"])
        self.assertIsNone(tl["classes"][0]["objects"])

    def test_counts_are_max_simultaneous_per_second(self):
        dets = [det(0.2, track=1), det(0.2, track=2, box=(400, 400, 450, 500)), det(0.5, track=1),
                det(1.3, track=1)]
        counts = run(dets, duration=3)["counts"]["person"]
        self.assertEqual(counts, [2, 1, 0])

    def test_ids_in_order_of_appearance(self):
        dets = span(3, 4, track=5, box=(700, 700, 750, 800)) + span(0, 1, track=9)
        objs = run(dets, stitch=False)["objects"]
        self.assertEqual([(o["id"], o["raw_track_ids"]) for o in objs], [(1, [9]), (2, [5])])

    def test_best_detection_per_track(self):
        dets = [det(0, track=1, conf=0.5), det(0.1, track=1, conf=0.9), det(0.2, cid=3, cls="x", conf=0.4)]
        best = best_detections_per_track(dets)
        self.assertEqual(best["t1"]["conf"], 0.9)
        self.assertIn("c3", best)


TMP = tempfile.mkdtemp()


@override_settings(MEDIA_ROOT=TMP, UPLOAD_TMP_DIR=Path(TMP) / "tmp")
class TimelineWebTests(TestCase):
    def setUp(self):
        User = get_user_model()
        self.alice = User.objects.create_user("alice", password="pw-123456!")
        self.bob = User.objects.create_user("bob", password="pw-123456!")
        self.project = Project.objects.create(owner=self.alice, name="P")
        self.asset = ingest_upload(self.project, upload("v.mp4", mp4_bytes(seconds=5)), self.alice)
        self.job = Job.objects.create(project=self.project, asset=self.asset, type="detect", status="done",
                                      params={"conf": 0.25, "imgsz": 640, "vid_stride": 1, "track": True},
                                      result={"classes": [], "total_detections": 0, "outputs": {}})
        rows = span(0, 2, track=1) + span(2.6, 4, track=7, box=(105, 100, 155, 200))
        Detection.objects.bulk_create([
            Detection(job=self.job, frame_idx=d["frame_idx"], t_s=d["t_s"], class_id=0, class_name="person",
                      conf=d["conf"], x1=d["bbox"][0], y1=d["bbox"][1], x2=d["bbox"][2], y2=d["bbox"][3],
                      track_id=d["track_id"]) for d in rows])
        compute_and_store_timeline(self.job, TimelineParams())
        self.url = reverse("jobs:detail", args=[self.job.pk])

    def test_job_page_renders_timeline(self):
        self.client.force_login(self.alice)
        r = self.client.get(self.url)
        self.assertContains(r, 'id="timeline-data"')
        self.assertContains(r, "Rebuild timeline")
        self.assertEqual(r.context["timeline_data"]["objects"][0]["tracks"], [1, 7])

    def test_keyframes_of_the_same_video_are_pinned(self):
        from jobs.models import Keyframe

        self.client.force_login(self.alice)
        r = self.client.get(self.url)
        self.assertNotIn("keyframes", r.context["timeline_data"])
        self.assertContains(r, "to pin its keyframes here")
        kjob = Job.objects.create(project=self.project, asset=self.asset, type="keyframes", status="done",
                                  params={}, result={"n_keyframes": 2})
        for n, t in ((1, 0.5), (2, 3.0)):
            Keyframe.objects.create(job=kjob, number=n, frame_idx=int(t * 10), t_s=t,
                                    image=f"keyframes/kf{n:04d}.jpg", classes=["person"])
        r = self.client.get(self.url)
        kfs = r.context["timeline_data"]["keyframes"]
        self.assertEqual([(k["n"], k["t"]) for k in kfs], [(1, 0.5), (2, 3.0)])
        self.assertIn(f"/jobs/{kjob.pk}/file/keyframes/kf0001.jpg", kfs[0]["thumb"])
        self.assertContains(r, "2 keyframes from")

    def test_rebuild_with_different_settings(self):
        self.client.force_login(self.alice)
        r = self.client.post(reverse("jobs:timeline", args=[self.job.pk]),
                             {"merge_gap_s": "0.2", "min_duration_s": "0", "stitch_gap_s": "1", "stitch_dist": "0.1"})
        self.assertEqual(r.status_code, 302)
        self.job.refresh_from_db()
        self.assertEqual(self.job.tracked_objects.count(), 2, "stitch unchecked -> two objects")
        self.assertEqual(self.job.result["timeline"]["params"]["stitch"], False)

    def test_viewer_cannot_rebuild_outsider_cannot_read(self):
        ProjectMember.objects.create(project=self.project, user=self.bob, role="viewer")
        self.client.force_login(self.bob)
        self.assertEqual(self.client.get(self.url).status_code, 200)
        r = self.client.post(reverse("jobs:timeline", args=[self.job.pk]), {"merge_gap_s": "1"})
        self.assertEqual(r.status_code, 403)
        ProjectMember.objects.all().delete()
        self.assertEqual(self.client.get(reverse("jobs:timeline-export", args=[self.job.pk, "csv"])).status_code, 404)
        self.assertEqual(self.client.get(f"/api/jobs/{self.job.pk}/timeline").status_code, 404)

    def test_exports(self):
        self.client.force_login(self.alice)
        csv_text = self.client.get(reverse("jobs:timeline-export", args=[self.job.pk, "csv"])).content.decode()
        self.assertIn("object_id,class,start_s", csv_text)
        self.assertIn("1 7", csv_text)
        j = self.client.get(reverse("jobs:timeline-export", args=[self.job.pk, "json"])).json()
        self.assertEqual(j["objects"][0]["raw_track_ids"], [1, 7])
        self.assertEqual(j["asset_sha256"], self.asset.sha256)

    def test_api_get_and_rebuild(self):
        self.client.force_login(self.alice)
        r = self.client.get(f"/api/jobs/{self.job.pk}/timeline")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(len(r.json()["objects"]), 1)
        r = self.client.post(f"/api/jobs/{self.job.pk}/timeline", {"stitch": False, "min_duration_s": 0},
                             content_type="application/json")
        self.assertEqual(r.json()["n_objects"], 2)

    def test_invalid_settings_rejected(self):
        self.client.force_login(self.alice)
        self.client.post(reverse("jobs:timeline", args=[self.job.pk]), {"merge_gap_s": "-1"})
        self.job.refresh_from_db()
        self.assertEqual(self.job.tracked_objects.count(), 1)

    def test_thumb_key_validated(self):
        self.client.force_login(self.alice)
        self.assertEqual(self.client.get(f"/jobs/{self.job.pk}/thumb/..%2Fx.jpg").status_code, 404)
        self.assertEqual(self.client.get(f"/jobs/{self.job.pk}/thumb/t1.jpg").status_code, 404)
