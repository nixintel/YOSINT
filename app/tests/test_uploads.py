import tempfile
from pathlib import Path

from django.contrib.auth import get_user_model
from django.test import TestCase, override_settings

from assets.services import ingest_upload, limits_from_settings
from assets.validation import UploadRejected
from projects.models import Project
from sitesettings.models import SiteSettings

from .helpers import jpeg_bytes, mp4_bytes, png_bytes, upload

TMP = tempfile.mkdtemp()


@override_settings(MEDIA_ROOT=TMP, UPLOAD_TMP_DIR=Path(TMP) / "tmp")
class UploadValidationTests(TestCase):
    def setUp(self):
        self.user = get_user_model().objects.create_user("alice", password="pw-123456!")
        self.project = Project.objects.create(owner=self.user, name="P")

    def ingest(self, name, data):
        return ingest_upload(self.project, upload(name, data), self.user)

    def test_valid_jpeg_accepted_with_hash_and_dimensions(self):
        a = self.ingest("photo.JPG", jpeg_bytes(64, 48))
        self.assertEqual((a.kind, a.ext, a.width, a.height), ("image", "jpg", 64, 48))
        self.assertEqual(len(a.sha256), 64)
        self.assertTrue((Path(TMP) / a.file.name).is_file())

    def test_valid_mp4_accepted_with_video_metadata(self):
        a = self.ingest("clip.mp4", mp4_bytes(seconds=2))
        self.assertEqual(a.kind, "video")
        self.assertAlmostEqual(a.duration_s, 2.0, delta=0.2)
        self.assertEqual((a.width, a.height), (160, 120))
        self.assertAlmostEqual(a.fps, 10.0, delta=0.01)

    def test_renamed_executable_rejected(self):
        exe = b"MZ\x90\x00" + b"\x00" * 60 + b"PE\x00\x00" + b"\x00" * 400
        with self.assertRaisesMessage(UploadRejected, "does not match"):
            self.ingest("evil.jpg", exe)

    def test_png_named_jpg_rejected(self):
        with self.assertRaises(UploadRejected):
            self.ingest("fake.jpg", png_bytes())

    def test_corrupt_jpeg_rejected(self):
        data = jpeg_bytes(200, 200)
        with self.assertRaises(UploadRejected):
            self.ingest("broken.jpg", data[: len(data) // 3])

    def test_unsupported_extension_rejected(self):
        with self.assertRaisesMessage(UploadRejected, "not supported"):
            self.ingest("notes.txt", b"hello")

    def test_garbage_named_mp4_rejected(self):
        with self.assertRaises(UploadRejected):
            self.ingest("clip.mp4", b"\x00" * 4096)

    def test_over_length_video_rejected(self):
        s = SiteSettings.load()
        s.max_video_seconds = 1
        s.save()
        with self.assertRaisesMessage(UploadRejected, "limit"):
            self.ingest("long.mp4", mp4_bytes(seconds=3))

    def test_extension_disabled_by_admin_rejected(self):
        s = SiteSettings.load()
        s.image_extensions = "png"
        s.save()
        with self.assertRaisesMessage(UploadRejected, "not supported"):
            self.ingest("photo.jpg", jpeg_bytes())

    def test_size_limit(self):
        limits = limits_from_settings()
        limits.max_bytes = 100
        with self.assertRaises(UploadRejected):
            ingest_upload(self.project, upload("p.jpg", jpeg_bytes(300, 300)), self.user, limits)

    def test_rejected_upload_leaves_no_files(self):
        with self.assertRaises(UploadRejected):
            self.ingest("evil.jpg", b"MZ" + b"\x00" * 100)
        self.assertEqual(self.project.assets.count(), 0)
        self.assertEqual(list((Path(TMP) / "tmp").glob("*.part")), [])


class SiteSettingsTests(TestCase):
    def test_cannot_enable_unsupported_extension(self):
        from django.core.exceptions import ValidationError

        s = SiteSettings.load()
        s.image_extensions = "jpg,exe"
        with self.assertRaises(ValidationError):
            s.full_clean()
