"""Updating yt-dlp from GitHub. GitHub is faked: fake releases are small zip apps built here.

    docker compose run --rm web python manage.py test tests.test_ytdlp_update
"""

import hashlib
import io
import json
import os
import sys
import tempfile
import zipfile
from pathlib import Path
from unittest import mock

from django.contrib.auth import get_user_model
from django.core.cache import cache
from django.test import SimpleTestCase, TestCase
from django.urls import reverse

from cameras import ytdlp_update as up
from cameras.models import Camera
from projects.models import Project
from sitesettings.models import SiteSettings
from vision import ytdlp


def fake_release(version: str) -> bytes:
    """A zip app laid out like yt-dlp's single-file build: importable package + `--version` entry point."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("__main__.py", f"print({version!r})\n")
        z.writestr("yt_dlp/__init__.py", "from . import version\nclass YoutubeDL:\n    pass\n")
        z.writestr("yt_dlp/version.py", f"__version__ = {version!r}\n")
    return b"#!/usr/bin/env python3\n" + buf.getvalue()


def sums_for(blob: bytes, name="yt-dlp") -> bytes:
    return f"{'0' * 64}  yt-dlp.exe\n{hashlib.sha256(blob).hexdigest()}  {name}\n".encode()


class DataDirMixin:
    def setUp(self):
        super().setUp()
        self.tmp = tempfile.TemporaryDirectory()
        self.env = mock.patch.dict(os.environ, {"YOSINT_DATA_DIR": self.tmp.name})
        self.env.start()
        for k in (up.LATEST_KEY, up.STREAMS_KEY, up.LOCK_KEY):
            cache.delete(k)
        self.saved_modules = {k: v for k, v in sys.modules.items() if k == "yt_dlp" or k.startswith("yt_dlp.")}
        self.saved_path = list(sys.path)

    def tearDown(self):
        # put the real yt-dlp back for the other tests
        for k in [k for k in sys.modules if k == "yt_dlp" or k.startswith("yt_dlp.")]:
            del sys.modules[k]
        sys.modules.update(self.saved_modules)
        sys.path[:] = self.saved_path
        self.env.stop()
        self.tmp.cleanup()
        for k in (up.LATEST_KEY, up.STREAMS_KEY, up.LOCK_KEY):
            cache.delete(k)
        super().tearDown()

    def put(self, version: str, current=True) -> Path:
        d = ytdlp.vendor_dir() / version
        d.mkdir(parents=True, exist_ok=True)
        (d / "yt-dlp").write_bytes(fake_release(version))
        if current:
            (ytdlp.vendor_dir() / "current").write_text(version)
        return d


class LoaderTests(DataDirMixin, SimpleTestCase):
    def test_version_key(self):
        self.assertGreater(ytdlp.version_key("2026.12.20"), ytdlp.version_key("2026.12.12"))
        self.assertGreater(ytdlp.version_key("2026.12.12.1"), ytdlp.version_key("2026.12.12"))
        self.assertEqual(ytdlp.version_key("1.2; rm -rf"), ())
        self.assertEqual(ytdlp.version_key(None), ())

    def test_newer_of_bundled_and_installed_wins(self):
        with mock.patch("vision.ytdlp.bundled_version", return_value="2026.12.12"):
            self.assertEqual(ytdlp.desired(), ("2026.12.12", None))  # nothing installed
            self.put("2099.1.1")
            version, path = ytdlp.desired()
            self.assertEqual(version, "2099.1.1")
            self.assertEqual(path, ytdlp.vendor_dir() / "2099.1.1" / "yt-dlp")
            self.put("2020.1.1")  # older than the image's: the image wins (a rebuild supersedes an old update)
            self.assertEqual(ytdlp.desired(), ("2026.12.12", None))

    def test_broken_install_ignored(self):
        self.put("2099.1.1")
        (ytdlp.vendor_dir() / "current").write_text("../../etc")
        self.assertIsNone(ytdlp.installed())
        (ytdlp.vendor_dir() / "current").write_text("2099.2.2")  # no such directory
        self.assertIsNone(ytdlp.installed())

    def test_load_switches_versions_in_a_running_process(self):
        with mock.patch("vision.ytdlp.bundled_version", return_value="2000.1.1"):
            self.put("2099.1.1")
            mod = ytdlp.load()
            self.assertEqual(mod.version.__version__, "2099.1.1")
            self.assertIs(ytdlp.load(), mod)  # no re-import when nothing changed
            self.put("2099.2.2")
            self.assertEqual(ytdlp.load().version.__version__, "2099.2.2")
            self.assertEqual(sum(str(ytdlp.vendor_dir()) in p for p in sys.path), 1)  # old path removed


class InstallTests(DataDirMixin, TestCase):
    def fake_github(self, version="2099.1.1", blob=None, sums=None, api_error=None):
        blob = fake_release(version) if blob is None else blob
        sums = sums_for(blob) if sums is None else sums

        def get(url, max_bytes, timeout=30):
            if url == up.LATEST_API:
                if api_error:
                    raise OSError(api_error)
                return json.dumps({"tag_name": version, "published_at": "2099-01-01T00:00:00Z"}).encode()
            if url.endswith("/SHA2-256SUMS"):
                return sums
            if url.endswith("/yt-dlp"):
                return blob
            raise AssertionError(url)

        return mock.patch("cameras.ytdlp_update._get", side_effect=get)

    def test_install_latest(self):
        self.put("2000.1.1")  # an older update, to be cleaned up
        with self.fake_github(), mock.patch("vision.ytdlp.bundled_version", return_value="2026.12.12"):
            self.assertEqual(up.install(), "2099.1.1")
            self.assertEqual(ytdlp.desired_version(), "2099.1.1")
            self.assertEqual(sys.modules["yt_dlp"].version.__version__, "2099.1.1")  # this process switched
        names = sorted(p.name for p in ytdlp.vendor_dir().iterdir())
        self.assertEqual(names, ["2099.1.1", "current"])
        self.assertIsNone(cache.get(up.LOCK_KEY))

    def test_checksum_mismatch_changes_nothing(self):
        self.put("2000.1.1")
        with self.fake_github(sums=sums_for(b"something else")), self.assertRaisesRegex(up.UpdateError, "checksum"):
            up.install()
        self.assertEqual(ytdlp.installed()[0], "2000.1.1")
        self.assertEqual(sorted(p.name for p in ytdlp.vendor_dir().iterdir()), ["2000.1.1", "current"])

    def test_release_that_lies_about_its_version_is_rejected(self):
        blob = fake_release("2099.9.9")  # runs, but isn't the version the release says
        with self.fake_github(version="2099.1.1", blob=blob), self.assertRaisesRegex(up.UpdateError, "didn't run"):
            up.install()
        self.assertIsNone(ytdlp.installed())

    def test_missing_from_sums(self):
        with self.fake_github(sums=b"abc  other\n"), self.assertRaisesRegex(up.UpdateError, "doesn't list"):
            up.install()

    def test_one_update_at_a_time(self):
        cache.add(up.LOCK_KEY, 1, 60)
        with self.assertRaisesRegex(up.UpdateError, "already running"):
            up.install("2099.1.1")

    def test_only_github(self):
        with self.assertRaisesRegex(up.UpdateError, "Refusing"):
            up._get("https://evil.example/yt-dlp", 10)

    def test_check_and_status(self):
        with mock.patch("vision.ytdlp.bundled_version", return_value="2026.12.12"):
            with self.fake_github():
                info = up.check_latest()
            self.assertEqual(info["version"], "2099.1.1")
            with self.fake_github(api_error="boom"):
                self.assertEqual(up.check_latest()["version"], "2099.1.1")  # cached: GitHub not asked again
                info = up.check_latest(force=True)
            self.assertIn("boom", info["error"])
            self.assertEqual(info["version"], "2099.1.1")  # an error keeps what we knew
            st = up.status()
            self.assertTrue(st["update_available"])
            self.assertEqual((st["in_use"], st["latest"]), ("2026.12.12", "2099.1.1"))
            self.put("2099.1.1")
            up.publish_streams_version()
            self.assertFalse(up.status()["update_available"])
            cache.set(up.STREAMS_KEY, "2026.12.12")  # the streams container still runs an old one
            self.assertTrue(up.status()["update_available"])

    def test_periodic_check_only_with_cameras(self):
        with self.fake_github() as get:
            up.periodic_check()
            get.assert_not_called()  # cameras are off by default: no calls to GitHub
            s = SiteSettings.load()
            s.allow_cameras = True
            s.save()
            up.periodic_check()
            up.periodic_check()  # second time: within 6 h, cached
            self.assertEqual(get.call_count, 1)


class UpdatePageTests(DataDirMixin, TestCase):
    def setUp(self):
        super().setUp()
        User = get_user_model()
        self.admin = User.objects.create_user("admin", password="pw-123456!", is_staff=True)
        self.bob = User.objects.create_user("bob", password="pw-123456!")
        s = SiteSettings.load()
        s.allow_cameras = True
        s.save()
        cache.set(up.LATEST_KEY, {"version": "2099.1.1", "url": "https://github.com/x", "published": "",
                                  "checked_at": "2026-12-22T10:00:00+00:00", "error": ""})

    def test_banner_for_staff_only(self):
        self.client.force_login(self.bob)
        self.assertNotContains(self.client.get(reverse("projects:list")), "yt-dlp 2099.1.1")
        self.client.force_login(self.admin)
        r = self.client.get(reverse("projects:list"))
        self.assertContains(r, "yt-dlp 2099.1.1")
        self.assertContains(r, reverse("cameras:ytdlp-update"))
        r = self.client.get(reverse("sitesettings:edit"))
        self.assertContains(r, 'id="ytdlp"')
        self.assertContains(r, "Update to 2099.1.1")

    def test_no_banner_when_cameras_are_off_or_up_to_date(self):
        self.client.force_login(self.admin)
        with mock.patch("vision.ytdlp.bundled_version", return_value="2099.1.1"):
            self.assertNotContains(self.client.get(reverse("projects:list")), "yt-dlp 2099.1.1")
        s = SiteSettings.load()
        s.allow_cameras = False
        s.save()
        self.assertNotContains(self.client.get(reverse("projects:list")), "yt-dlp 2099.1.1")

    def test_update_is_staff_only_and_post_only(self):
        url = reverse("cameras:ytdlp-update")
        self.client.force_login(self.bob)
        with mock.patch("cameras.ytdlp_update.install") as install:
            r = self.client.post(url)
            self.assertEqual(r.status_code, 302)
            self.assertIn("/admin/login", r["Location"])
            install.assert_not_called()
            self.client.force_login(self.admin)
            self.assertEqual(self.client.get(url).status_code, 405)
            install.return_value = "2099.1.1"
            r = self.client.post(url, {"next": "/projects/"}, follow=True)
            install.assert_called_once()
            self.assertContains(r, "yt-dlp 2099.1.1 is installed")
            install.side_effect = up.UpdateError("checksum")
            r = self.client.post(url, {"next": "//evil.example/"}, follow=False)
            self.assertTrue(r["Location"].startswith("/settings/"))  # no open redirect

    def test_site_cameras_restart_after_an_update(self):
        project = Project.objects.create(owner=self.admin, name="P")
        site = Camera.objects.create(project=project, name="YT", kind=Camera.SITE, url="https://www.twitch.tv/x")
        rtsp = Camera.objects.create(project=project, name="Gate", url="rtsp://10.0.0.5/s1")
        with mock.patch("vision.ytdlp.bundled_version", return_value="2026.12.12"):
            before = site.config_hash(), rtsp.config_hash()
            self.put("2099.1.1")
            self.assertNotEqual(site.config_hash(), before[0])
            self.assertEqual(rtsp.config_hash(), before[1])
