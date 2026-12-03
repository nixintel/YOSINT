import tempfile
from pathlib import Path

from django.contrib.auth import get_user_model
from django.test import TestCase, override_settings
from django.urls import reverse

from assets.services import ingest_upload
from projects.models import Project, ProjectMember

from .helpers import jpeg_bytes, mp4_bytes, upload

TMP = tempfile.mkdtemp()


@override_settings(MEDIA_ROOT=TMP, UPLOAD_TMP_DIR=Path(TMP) / "tmp")
class ProjectIsolationTests(TestCase):
    def setUp(self):
        User = get_user_model()
        self.alice = User.objects.create_user("alice", password="pw-123456!")
        self.bob = User.objects.create_user("bob", password="pw-123456!")
        self.project = Project.objects.create(owner=self.alice, name="Alice's")
        self.asset = ingest_upload(self.project, upload("a.jpg", jpeg_bytes()), self.alice)

    def test_other_user_gets_404_everywhere(self):
        self.client.force_login(self.bob)
        for url in (
            reverse("projects:detail", args=[self.project.pk]),
            reverse("assets:detail", args=[self.asset.pk]),
            reverse("assets:file", args=[self.asset.pk]),
            f"/api/projects/{self.project.pk}",
            f"/api/projects/{self.project.pk}/assets",
            f"/api/assets/{self.asset.pk}",
        ):
            self.assertEqual(self.client.get(url).status_code, 404, url)
        self.assertEqual(self.client.get("/api/projects").json(), [])

    def test_anonymous_redirected_or_401(self):
        r = self.client.get(reverse("assets:file", args=[self.asset.pk]))
        self.assertEqual(r.status_code, 302)
        self.assertEqual(self.client.get("/api/projects").status_code, 401)

    def test_viewer_can_read_but_not_upload_or_delete(self):
        ProjectMember.objects.create(project=self.project, user=self.bob, role="viewer")
        self.client.force_login(self.bob)
        self.assertEqual(self.client.get(reverse("assets:file", args=[self.asset.pk])).status_code, 200)
        r = self.client.post(reverse("assets:upload", args=[self.project.pk]), {"files": upload("b.jpg", jpeg_bytes())})
        self.assertEqual(r.status_code, 403)
        r = self.client.post(reverse("assets:delete", args=[self.asset.pk]))
        self.assertEqual(r.status_code, 403)

    def test_editor_can_upload(self):
        ProjectMember.objects.create(project=self.project, user=self.bob, role="editor")
        self.client.force_login(self.bob)
        r = self.client.post(reverse("assets:upload", args=[self.project.pk]), {"files": upload("b.jpg", jpeg_bytes())})
        self.assertEqual(r.status_code, 302)
        self.assertEqual(self.project.assets.count(), 2)

    def test_api_upload_and_rejection(self):
        self.client.force_login(self.alice)
        url = f"/api/projects/{self.project.pk}/assets"
        r = self.client.post(url, {"file": upload("ok.jpg", jpeg_bytes())})
        self.assertEqual(r.status_code, 201, r.content)
        r = self.client.post(url, {"file": upload("bad.jpg", b"MZ" + b"\x00" * 50)})
        self.assertEqual(r.status_code, 400)

    def test_non_staff_cannot_open_global_settings(self):
        self.client.force_login(self.bob)
        self.assertEqual(self.client.get(reverse("sitesettings:edit")).status_code, 302)


@override_settings(MEDIA_ROOT=TMP, UPLOAD_TMP_DIR=Path(TMP) / "tmp")
class RangeRequestTests(TestCase):
    def test_video_supports_byte_ranges_for_seeking(self):
        user = get_user_model().objects.create_user("carol", password="pw-123456!")
        project = Project.objects.create(owner=user, name="V")
        data = mp4_bytes(seconds=1)
        asset = ingest_upload(project, upload("v.mp4", data), user)
        self.client.force_login(user)
        url = reverse("assets:file", args=[asset.pk])
        r = self.client.get(url, HTTP_RANGE="bytes=10-19")
        self.assertEqual(r.status_code, 206)
        self.assertEqual(b"".join(r.streaming_content), data[10:20])
        self.assertEqual(r["Content-Range"], f"bytes 10-19/{len(data)}")
        r = self.client.get(url, HTTP_RANGE=f"bytes={len(data) + 5}-")
        self.assertEqual(r.status_code, 416)
