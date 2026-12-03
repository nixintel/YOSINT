import csv
import hashlib
import io
import json
import tempfile
import zipfile
from pathlib import Path
from unittest import mock

from django.contrib.auth import get_user_model
from django.test import TestCase, override_settings
from django.urls import reverse

from assets.services import ingest_upload
from jobs.export import build_export
from jobs.models import CropGroup, Detection, Job, Keyframe
from jobs.schemas import ExportParams
from projects.models import Project, ProjectMember, Tag
from projects.search import SearchQuery, search
from projects.tagging import TagError, apply_tags, rename_tag

from .helpers import jpeg_bytes, upload

TMP = tempfile.mkdtemp()
AJAX = {"HTTP_X_REQUESTED_WITH": "fetch", "HTTP_ACCEPT": "application/json"}


class Base(TestCase):
    def setUp(self):
        User = get_user_model()
        self.alice = User.objects.create_user("alice", password="pw-123456!")
        self.bob = User.objects.create_user("bob", password="pw-123456!")
        self.viewer = User.objects.create_user("vera", password="pw-123456!")
        self.project = Project.objects.create(owner=self.alice, name="Airfields")
        ProjectMember.objects.create(project=self.project, user=self.viewer, role="viewer")
        self.other = Project.objects.create(owner=self.bob, name="Bob's")
        self.img = ingest_upload(self.project, upload("krasnodar_1.jpg", jpeg_bytes(400, 200)), self.alice)
        self.img2 = ingest_upload(self.project, upload("harbour.jpg", jpeg_bytes(300, 150, (0, 90, 200))), self.alice)
        self.bob_img = ingest_upload(self.other, upload("krasnodar_bob.jpg", jpeg_bytes(64, 64, (9, 9, 9))), self.bob)
        # a finished satellite run with three planes and a cut-out on disk
        self.sat = Job.objects.create(project=self.project, asset=self.img, type="satellite", status="done",
                                      params={"conf": 0.25}, model_snapshot={"name": "obb", "sha256": "abc"},
                                      result={"classes": [{"class_name": "plane", "detections": 3}], "width": 400,
                                              "height": 200, "crops": 1, "outputs": {"annotated": "annotated.jpg"}})
        self.dets = [Detection.objects.create(job=self.sat, class_id=0, class_name="plane", conf=c, x1=10 * i,
                                              y1=10, x2=10 * i + 20, y2=40,
                                              polygon=[[10 * i, 10], [10 * i + 20, 10], [10 * i + 20, 40], [10 * i, 40]])
                     for i, c in enumerate((0.9, 0.6, 0.3), 1)]
        self.sat.output_dir.mkdir(parents=True, exist_ok=True)
        (self.sat.output_dir / "annotated.jpg").write_bytes(jpeg_bytes())
        (self.sat.output_dir / "crops").mkdir(exist_ok=True)
        (self.sat.output_dir / f"crops/d{self.dets[0].pk}.jpg").write_bytes(jpeg_bytes(20, 20))
        self.bob_job = Job.objects.create(project=self.other, asset=self.bob_img, type="satellite", status="done",
                                          params={}, result={})
        Detection.objects.create(job=self.bob_job, class_id=0, class_name="plane", conf=0.99, x1=0, y1=0, x2=5, y2=5)


@override_settings(MEDIA_ROOT=TMP, UPLOAD_TMP_DIR=Path(TMP) / "tmp")
class TaggingTests(Base):
    def apply(self, user, **data):
        self.client.force_login(user)
        return self.client.post(reverse("projects:tags-apply", args=[self.project.pk]), data, **AJAX)

    def test_tag_and_untag_several_files(self):
        r = self.apply(self.alice, kind="asset", id=[self.img.pk, self.img2.pk], add="Decoy?, priority")
        self.assertEqual(r.status_code, 200)
        items = r.json()["items"]
        self.assertEqual(items[str(self.img.pk)], ["Decoy?", "priority"])
        self.assertEqual(Tag.objects.filter(project=self.project).count(), 2)
        # same tag in other case is reused, not duplicated
        self.apply(self.alice, kind="asset", id=[self.img.pk], add="DECOY?")
        self.assertEqual(Tag.objects.filter(project=self.project).count(), 2)
        r = self.apply(self.alice, kind="asset", id=[self.img2.pk], remove="priority")
        self.assertEqual(r.json()["items"][str(self.img2.pk)], ["Decoy?"])

    def test_tag_objects_keyframes_groups_and_runs(self):
        for kind, obj in (("job", self.sat), ("detection", self.dets[0])):
            r = self.apply(self.alice, kind=kind, id=[obj.pk], add="check")
            self.assertEqual(r.json()["items"][str(obj.pk)], ["check"], kind)
        self.assertEqual(list(self.dets[0].tags.values_list("name", flat=True)), ["check"])

    def test_other_projects_objects_are_ignored(self):
        r = self.apply(self.alice, kind="asset", id=[self.bob_img.pk], add="x")
        self.assertEqual(r.json()["items"], {})
        self.assertFalse(self.bob_img.tags.exists())
        # nor can alice tag in bob's project at all
        self.client.force_login(self.alice)
        r = self.client.post(reverse("projects:tags-apply", args=[self.other.pk]),
                             {"kind": "asset", "id": self.bob_img.pk, "add": "x"}, **AJAX)
        self.assertEqual(r.status_code, 404)

    def test_viewer_cannot_tag(self):
        r = self.apply(self.viewer, kind="asset", id=[self.img.pk], add="x")
        self.assertEqual(r.status_code, 403)

    def test_bad_input(self):
        self.assertEqual(self.apply(self.alice, kind="nope", id=["1"], add="x").status_code, 400)
        self.assertEqual(self.apply(self.alice, kind="asset", id=["not-a-uuid"], add="x").status_code, 400)
        with self.assertRaises(TagError):
            apply_tags(self.project, "detection", ["abc"], add=["x"])

    def test_tag_names_are_cleaned(self):
        apply_tags(self.project, "asset", [self.img.pk], add=["  lots   of\tspace  ", "y" * 100])
        names = sorted(self.img.tags.values_list("name", flat=True))
        self.assertEqual(names, ["lots of space", "y" * 64])

    def test_rename_merges_into_existing(self):
        apply_tags(self.project, "asset", [self.img.pk], add=["decoy"])
        apply_tags(self.project, "asset", [self.img2.pk], add=["possible decoy"])
        old = self.project.tags.get(name="possible decoy")
        merged = rename_tag(self.project, old.pk, "Decoy")
        self.assertEqual(merged.name, "decoy")
        self.assertEqual(self.project.tags.count(), 1)
        self.assertEqual(merged.assets.count(), 2)

    def test_rename_and_delete_views(self):
        apply_tags(self.project, "asset", [self.img.pk], add=["a"])
        t = self.project.tags.get()
        self.client.force_login(self.alice)
        self.client.post(reverse("projects:tag-rename", args=[self.project.pk, t.pk]), {"name": "b"})
        self.assertEqual(self.project.tags.get().name, "b")
        self.client.post(reverse("projects:tag-delete", args=[self.project.pk, t.pk]))
        self.assertFalse(self.project.tags.exists())
        self.assertTrue(type(self.img).objects.filter(pk=self.img.pk).exists())

    def test_notes(self):
        self.client.force_login(self.alice)
        r = self.client.post(reverse("projects:notes", args=[self.project.pk]),
                             {"kind": "job", "id": self.sat.pk, "notes": "Two planes look painted."}, **AJAX)
        self.assertEqual(r.status_code, 200)
        self.sat.refresh_from_db()
        self.assertEqual(self.sat.notes, "Two planes look painted.")
        r = self.client.post(reverse("projects:notes", args=[self.project.pk]),
                             {"kind": "detection", "id": self.dets[0].pk, "notes": "x"}, **AJAX)
        self.assertEqual(r.status_code, 400)  # detections have no notes

    def test_pages_show_tag_controls(self):
        apply_tags(self.project, "asset", [self.img.pk], add=["priority"])
        self.client.force_login(self.alice)
        r = self.client.get(reverse("projects:detail", args=[self.project.pk]))
        self.assertContains(r, 'data-tagbar data-kind="asset"')
        self.assertContains(r, "priority · 1")
        r = self.client.get(reverse("projects:detail", args=[self.project.pk]), {"tag": "PRIORITY"})
        self.assertEqual([a.pk for a in r.context["assets"]], [self.img.pk])
        r = self.client.get(reverse("jobs:detail", args=[self.sat.pk]) + "?view=cutouts")
        self.assertContains(r, 'data-tag-kind="detection"')
        self.assertContains(r, "Tags &amp; notes")
        r = self.client.get(reverse("assets:detail", args=[self.img.pk]))
        self.assertContains(r, 'data-kind="asset"')
        # a viewer sees tags but no controls
        self.client.force_login(self.viewer)
        r = self.client.get(reverse("projects:detail", args=[self.project.pk]))
        self.assertNotContains(r, "data-tagbar")
        self.assertContains(r, ">priority<")

    def test_api(self):
        self.client.force_login(self.alice)
        r = self.client.post(f"/api/projects/{self.project.pk}/tags/apply", {"kind": "detection",
                             "ids": [str(d.pk) for d in self.dets[:2]], "add": ["painted"]},
                             content_type="application/json")
        self.assertEqual(r.status_code, 200, r.content)
        r = self.client.get(f"/api/projects/{self.project.pk}/tags")
        self.assertEqual(r.json()[0]["detections"], 2)


@override_settings(MEDIA_ROOT=TMP, UPLOAD_TMP_DIR=Path(TMP) / "tmp")
class SearchTests(Base):
    def find(self, user=None, **params):
        sections = search(user or self.alice, SearchQuery.from_params(params))
        return {s.key: s for s in sections}

    def test_words_match_file_names_and_every_word_must_match(self):
        res = self.find(q="kras")
        self.assertEqual([a.pk for a in res["files"].rows], [self.img.pk])  # not bob's krasnodar_bob.jpg
        self.assertEqual(self.find(q="kras harbour")["files"].total, 0)

    def test_objects_by_class_and_confidence(self):
        res = self.find(q="plane krasnodar")
        row = res["objects"].rows[0]
        self.assertEqual((row["class_name"], row["n"], row["job"].pk), ("plane", 3, self.sat.pk))
        res = self.find(cls="plane", min_conf="0.5")
        self.assertEqual(res["objects"].rows[0]["n"], 2)
        self.assertEqual([a.pk for a in res["files"].rows], [self.img.pk])
        self.assertEqual(self.find(user=self.bob, cls="plane")["objects"].rows[0]["job"].pk, self.bob_job.pk)

    def test_by_tag(self):
        apply_tags(self.project, "detection", [self.dets[1].pk], add=["decoy"])
        apply_tags(self.project, "asset", [self.img2.pk], add=["decoy"])
        res = self.find(tag="Decoy")
        self.assertEqual([a.pk for a in res["files"].rows], [self.img2.pk])
        self.assertEqual([d.pk for d in res["objects"].tagged], [self.dets[1].pk])
        res = self.find(q="decoy")  # words also match tags
        self.assertEqual(res["files"].total, 1)

    def test_keyframes_and_groups(self):
        kjob = Job.objects.create(project=self.project, asset=self.img, type="keyframes", status="done", params={})
        kf = Keyframe.objects.create(job=kjob, number=1, frame_idx=10, t_s=1.0, image="keyframes/kf0001.jpg",
                                     classes=["person", "truck"], notes="checkpoint")
        g = CropGroup.objects.create(job=kjob, number=1, class_name="truck", size=3, label="white lorry")
        self.assertEqual([k.pk for k in self.find(q="truck")["keyframes"].rows], [kf.pk])
        self.assertEqual([k.pk for k in self.find(cls="truck")["keyframes"].rows], [kf.pk])
        self.assertEqual([x.pk for x in self.find(q="lorry")["groups"].rows], [g.pk])

    def test_page_and_bad_params(self):
        self.client.force_login(self.alice)
        r = self.client.get(reverse("search"), {"q": "plane", "project": "nonsense", "min_conf": "x",
                                                "since": "not-a-date"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.context["n_results"], 0)  # unknown project id -> nothing, not an error
        r = self.client.get(reverse("search"), {"q": "plane"})
        self.assertContains(r, "Detected objects")
        r = self.client.get("/api/search", {"q": "kras"})
        self.assertEqual(r.json()["sections"]["files"]["total"], 1)


@override_settings(MEDIA_ROOT=TMP, UPLOAD_TMP_DIR=Path(TMP) / "tmp")
class ExportTests(Base):
    def export(self, **params):
        job = Job.objects.create(project=self.project, type="export", created_by=self.alice,
                                 params=ExportParams(**params).model_dump())
        res = build_export(job, lambda *a: None, lambda: False)
        return job, res, zipfile.ZipFile(job.output_dir / res["outputs"]["export"])

    def test_create_via_page(self):
        self.client.force_login(self.viewer)  # read access is enough to export
        with mock.patch("jobs.tasks.run_export.delay") as delay:
            delay.return_value.id = "c1"
            r = self.client.post(reverse("projects:export", args=[self.project.pk]),
                                 {"include_originals": "on", "include_runs": "on"})
        job = Job.objects.get(type="export")
        self.assertRedirects(r, reverse("jobs:detail", args=[job.pk]), fetch_redirect_response=False)
        self.assertEqual((job.params["include_media"], job.params["include_labels"]), (False, False))
        delay.assert_called_once()
        r = self.client.post(reverse("projects:export", args=[self.project.pk]), {"tag": "missing"})
        self.assertEqual(Job.objects.filter(type="export").count(), 1)

    def test_zip_contents_and_manifest(self):
        apply_tags(self.project, "detection", [self.dets[0].pk], add=["painted"])
        self.sat.notes = "check by eye"
        self.sat.save()
        job, res, z = self.export()
        names = set(z.namelist())
        self.assertEqual(res["unverified"], [])
        self.assertIn("files/krasnodar_1.jpg", names)
        man = json.loads(z.read("manifest.json"))
        f = next(x for x in man["files"] if x["original_name"] == "krasnodar_1.jpg")
        self.assertTrue(f["verified"])
        self.assertEqual(f["sha256_at_export"], self.img.sha256)
        # every listed hash is right
        for arc, digest in man["contents"].items():
            self.assertEqual(hashlib.sha256(z.read(arc)).hexdigest(), digest, arc)
        run = man["runs"][0]
        folder = run["folder"]
        self.assertEqual((run["notes"], run["model"]["sha256"]), ("check by eye", "abc"))
        for part in ("run.json", "detections.csv", "annotated.jpg", "labels/krasnodar_1.txt", "labels/classes.txt"):
            self.assertIn(folder + part, names)
        self.assertTrue(any(n.startswith(folder + "cutouts/plane/") for n in names))
        rows = list(csv.DictReader(io.StringIO(z.read(folder + "detections.csv").decode())))
        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[0]["tags"], "painted")
        label = z.read(folder + "labels/krasnodar_1.txt").decode().splitlines()[0].split()
        self.assertEqual(len(label), 9)  # OBB: class + 4 corners
        self.assertAlmostEqual(float(label[1]), 10 / 400)
        self.assertIn("README.txt", names)

    def test_tag_scope_and_options(self):
        apply_tags(self.project, "asset", [self.img2.pk], add=["harbours"])
        job, res, z = self.export(tag="harbours")
        self.assertEqual((res["n_files"], res["n_runs"]), (1, 0))  # the satellite run is on another file
        job, res, z = self.export(include_originals=False, include_media=False, include_labels=False)
        names = z.namelist()
        self.assertFalse(any(n.startswith("files/") for n in names))
        self.assertFalse(any("annotated" in n or "cutouts/" in n or "labels/" in n for n in names))

    def test_changed_file_is_flagged(self):
        path = Path(TMP) / self.img2.file.name
        path.write_bytes(path.read_bytes() + b"tampered")
        job, res, z = self.export()
        self.assertEqual(res["unverified"], ["harbour.jpg"])

    def test_export_page_and_download(self):
        job, res, z = self.export()
        job.status = "done"
        job.result = res
        job.save()
        self.client.force_login(self.alice)
        r = self.client.get(reverse("jobs:detail", args=[job.pk]))
        self.assertContains(r, "match their upload hash")
        r = self.client.get(reverse("jobs:output", args=[job.pk, "export"]))
        self.assertEqual(r["Content-Type"], "application/zip")
        self.assertIn("Airfields_export_", r["Content-Disposition"])
        r = self.client.get(reverse("projects:detail", args=[self.project.pk]))
        self.assertContains(r, "⬇ Download")
        self.client.force_login(self.bob)
        self.assertEqual(self.client.get(reverse("jobs:output", args=[job.pk, "export"])).status_code, 404)
