"""Adding videos to a project from a link (yt-dlp). yt-dlp and DNS are faked, so these never touch the network.

    docker compose run --rm web python manage.py test tests.test_url_import
"""

import shutil
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from django.contrib.auth import get_user_model
from django.core.exceptions import PermissionDenied
from django.test import SimpleTestCase, TestCase, override_settings
from django.urls import reverse

from assets.models import MediaAsset
from jobs.models import Job
from jobs.services import JobRejected, create_fetch_jobs
from jobs.tasks import run_fetch
from projects.models import Project, ProjectMember
from sitesettings.models import SiteSettings
from vision import fetch as vf

from .helpers import mp4_bytes

TMP = tempfile.mkdtemp()
PUBLIC = lambda host: ["93.184.215.14"]  # noqa: E731  (a public address for any host)

INFO = {"_type": "video", "extractor_key": "Twitter", "id": "1790000000000000000", "title": "Convoy on the M6",
        "uploader": "Some Account", "uploader_id": "some_account", "uploader_url": "https://x.com/some_account",
        "timestamp": 1735000000, "duration": 42.0, "description": "Filmed this morning",
        "webpage_url": "https://x.com/some_account/status/1790000000000000000", "ext": "mp4",
        "format": "http-2176 - 1280x720", "url": "https://video.twimg.com/ext_tw_video/1/pu/vid/1280x720/a.mp4"}


class DownloadError(Exception):
    pass


def fake_ytdlp(info=None, error=None, download_error=None, data=b"\x00" * 2048, ext="mp4", hook_events=None,
               calls=None):
    """A stand-in yt_dlp module. extract_info returns `info` (or raises DownloadError(error));
    process_ie_result sends `hook_events` to the progress hooks and writes `data` where outtmpl says."""

    class YoutubeDL:
        def __init__(self, opts):
            self.params = opts
            if calls is not None:
                calls.append(self)

        def extract_info(self, url, download=False):
            assert download is False
            if error:
                raise DownloadError(error)
            return info

        def process_ie_result(self, ie, download=True):
            for ev in hook_events or [{"status": "downloading", "downloaded_bytes": 1024, "total_bytes": 2048},
                                      {"status": "finished"}]:
                for h in self.params["progress_hooks"]:
                    h(ev)
            if download_error:
                raise DownloadError(download_error)
            out = Path(self.params["outtmpl"]["default"].replace("%(ext)s", ext))
            out.write_bytes(data)
            return {**ie, "requested_downloads": [{"filepath": str(out)}]}

    mod = SimpleNamespace(YoutubeDL=YoutubeDL, version=SimpleNamespace(__version__="2026.12.01"),
                          utils=SimpleNamespace(download_range_func=lambda chapters, ranges: ("ranges", ranges)))
    return mock.patch("vision.fetch.load_ytdlp", return_value=mod)


class UrlCheckTests(SimpleTestCase):
    def test_public_link_is_tidied(self):
        self.assertEqual(vf.check_media_url(" HTTPS://X.com/a/status/1?s=20#frag ", PUBLIC),
                         "https://x.com/a/status/1?s=20")

    def test_rejects_other_schemes_logins_and_ports(self):
        for url in ("file:///etc/passwd", "ftp://example.com/a.mp4", "rtsp://cam/stream", "javascript:alert(1)",
                    "https://user:pw@example.com/v", "https://example.com:8080/v", "", "https://a b.com/"):
            with self.subTest(url=url), self.assertRaises(vf.FetchError):
                vf.check_media_url(url, PUBLIC)

    def test_rejects_internal_addresses(self):
        for url in ("http://localhost/x", "http://127.0.0.1/x", "http://169.254.169.254/latest/meta-data",
                    "http://10.0.0.5/v.mp4", "http://192.168.1.10/v.mp4", "http://[::1]/x", "http://nas.local/v",
                    "http://metadata.google.internal/x", "http://100.64.0.1/x"):
            with self.subTest(url=url), self.assertRaises(vf.FetchError):
                vf.check_media_url(url, PUBLIC)

    def test_host_resolving_to_a_private_address_is_rejected(self):
        with self.assertRaisesRegex(vf.FetchError, "local network"):
            vf.check_media_url("https://evil.example/v", lambda h: ["93.184.215.14", "10.1.2.3"])
        with self.assertRaisesRegex(vf.FetchError, "local network"):
            vf.check_media_url("https://evil.example/v", lambda h: ["::ffff:127.0.0.1"])

    def test_unknown_host(self):
        with self.assertRaisesRegex(vf.FetchError, "Couldn't find"):
            vf.check_media_url("https://no-such-host.example/v", lambda h: [])

    def test_parse_time(self):
        self.assertIsNone(vf.parse_time(""))
        self.assertIsNone(vf.parse_time(None))
        self.assertEqual(vf.parse_time("90"), 90)
        self.assertEqual(vf.parse_time("1:30"), 90)
        self.assertEqual(vf.parse_time("01:02:03"), 3723)
        self.assertEqual(vf.parse_time("2.5"), 2.5)
        for bad in ("abc", "-5", "1:2:3:4", "1:300"):
            with self.subTest(bad=bad), self.assertRaises(vf.FetchError):
                vf.parse_time(bad)

    def test_safe_name(self):
        self.assertEqual(vf.safe_name("a/b\\c: \"d\"", "xyz", "mp4"), "a b c d [xyz].mp4")
        self.assertEqual(vf.safe_name("", "", "webm"), "video.webm")
        self.assertEqual(vf.safe_name("../../etc", "1", "mp4"), "etc [1].mp4")
        self.assertLessEqual(len(vf.safe_name("x" * 400, "id", "mp4")), 160)


class FetchTests(SimpleTestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.dir, ignore_errors=True)

    def run_fetch(self, url="https://x.com/some_account/status/1790000000000000000", **kw):
        kw.setdefault("max_bytes", 10 * 1024**2)
        kw.setdefault("max_seconds", 300)
        return vf.fetch(url, self.dir, resolve=PUBLIC, **kw)

    def test_downloads_and_records_provenance(self):
        seen = []
        calls = []
        with fake_ytdlp(INFO, calls=calls):
            got = self.run_fetch(progress=lambda f, m: seen.append((f, m)))
        self.assertTrue(got.path.is_file())
        self.assertEqual(got.original_name, "Convoy on the M6 [1790000000000000000].mp4")
        src = got.source
        self.assertEqual(src["site"], "Twitter")
        self.assertEqual(src["uploader"], "Some Account")
        self.assertEqual(src["uploader_url"], "https://x.com/some_account")
        self.assertEqual(src["webpage_url"], INFO["webpage_url"])
        self.assertEqual(src["yt_dlp"], "2026.12.01")
        self.assertTrue(src["uploaded_at"].startswith("2024-12-24"))
        self.assertIn("fetched_at", src)
        self.assertNotIn("section", src)
        self.assertTrue(any("Downloading 50%" in m for _, m in seen))
        opts = calls[0].params
        self.assertTrue(opts["noplaylist"])
        self.assertEqual(opts["playlist_items"], "1:2")
        self.assertEqual(opts["max_filesize"], 10 * 1024**2)
        self.assertNotIn("download_ranges", opts)

    def test_live_stream_is_refused(self):
        with fake_ytdlp({**INFO, "live_status": "is_live"}), self.assertRaisesRegex(vf.FetchError, "live camera"):
            self.run_fetch()

    def test_too_long_suggests_a_part(self):
        with fake_ytdlp({**INFO, "duration": 3600}), self.assertRaisesRegex(vf.FetchError, "From and To"):
            self.run_fetch()

    def test_part_of_a_long_video(self):
        calls = []
        with fake_ytdlp({**INFO, "duration": 3600}, calls=calls):
            got = self.run_fetch(start_s=60, end_s=120)
        self.assertEqual(calls[0].params["download_ranges"], ("ranges", [(60, 120)]))
        self.assertEqual(got.source["section"], {"start_s": 60, "end_s": 120})

    def test_open_ended_part_is_clipped_to_the_video(self):
        calls = []
        with fake_ytdlp({**INFO, "duration": 100}, calls=calls):
            self.run_fetch(start_s=30)
        self.assertEqual(calls[0].params["download_ranges"], ("ranges", [(30, 100)]))

    def test_part_checks(self):
        with fake_ytdlp(INFO), self.assertRaisesRegex(vf.FetchError, "after the end"):
            self.run_fetch(start_s=50)
        with fake_ytdlp({**INFO, "duration": 3600}), self.assertRaisesRegex(vf.FetchError, "longer than"):
            self.run_fetch(start_s=0, end_s=1000)
        with fake_ytdlp(INFO), self.assertRaisesRegex(vf.FetchError, "after the start"):
            self.run_fetch(start_s=20, end_s=10)

    def test_playlists(self):
        with fake_ytdlp({"_type": "playlist", "entries": [INFO, INFO]}), self.assertRaisesRegex(vf.FetchError, "several videos"):
            self.run_fetch()
        with fake_ytdlp({"_type": "playlist", "entries": []}), self.assertRaisesRegex(vf.FetchError, "No video"):
            self.run_fetch()
        with fake_ytdlp({"_type": "playlist", "entries": [INFO]}):
            self.assertTrue(self.run_fetch().path.is_file())

    def test_too_big(self):
        with fake_ytdlp({**INFO, "filesize_approx": 50 * 1024**2}), self.assertRaisesRegex(vf.FetchError, "MB"):
            self.run_fetch()
        events = [{"status": "downloading", "downloaded_bytes": 11 * 1024**2}]
        with fake_ytdlp(INFO, hook_events=events), self.assertRaisesRegex(vf.FetchError, "larger than"):
            self.run_fetch()

    def test_redirect_to_an_internal_address_is_refused(self):
        info = {**INFO, "requested_formats": [{"url": "http://10.0.0.8/secret.mp4"}, {"url": INFO["url"]}]}
        with fake_ytdlp(info), self.assertRaisesRegex(vf.FetchError, "redirected"):
            self.run_fetch()
        with fake_ytdlp({**INFO, "webpage_url": "http://127.0.0.1:8000/admin"}), self.assertRaises(vf.FetchError):
            self.run_fetch()

    def test_cancel_during_download(self):
        with fake_ytdlp(INFO), self.assertRaises(vf.Cancelled):
            self.run_fetch(cancelled=lambda: True)

    def test_site_errors_are_explained(self):
        cases = {
            "ERROR: [youtube] abc: Sign in to confirm your age": "logged-in accounts",
            "ERROR: [youtube] abc: Sign in to confirm you're not a bot": "refusing requests",
            "ERROR: HTTP Error 429: Too Many Requests": "refusing requests",
            "ERROR: Unsupported URL: https://example.com/": "No video was found",
            "ERROR: [instagram] x: This content is private": "logged-in accounts",
            "ERROR: [vimeo] 1: HTTP Error 404: Not Found": "wasn't found",
            "ERROR: something odd": "The site said: something odd",
        }
        for err, expect in cases.items():
            with self.subTest(err=err), fake_ytdlp(error=err), self.assertRaisesRegex(vf.FetchError, expect):
                self.run_fetch()

    def test_no_file(self):
        with fake_ytdlp(INFO, download_error="ERROR: unable to download video data: HTTP Error 403"):
            with self.assertRaisesRegex(vf.FetchError, "The site said"):
                self.run_fetch()


@override_settings(MEDIA_ROOT=TMP, UPLOAD_TMP_DIR=Path(TMP) / "tmp")
class FetchJobTests(TestCase):
    def setUp(self):
        User = get_user_model()
        self.owner = User.objects.create_user("owner", password="pw-123456")
        self.viewer = User.objects.create_user("viewer", password="pw-123456")
        self.project = Project.objects.create(name="P", owner=self.owner)
        ProjectMember.objects.create(project=self.project, user=self.viewer, role="viewer")
        s = SiteSettings.load()
        s.allow_url_import = True
        s.save()

    def create(self, urls, user=None, **kw):
        with mock.patch("jobs.tasks.run_fetch.delay") as delay, mock.patch("vision.fetch._resolve", PUBLIC):
            delay.return_value.id = "c1"
            return create_fetch_jobs(user or self.owner, self.project, urls, **kw)

    def test_creates_one_job_per_link(self):
        jobs = self.create(["https://x.com/a/status/1", "", "https://x.com/a/status/1", "https://vimeo.com/2"],
                           start_s="1:00", end_s="2:00")
        self.assertEqual(len(jobs), 2)
        self.assertEqual(jobs[0].type, Job.FETCH)
        self.assertIsNone(jobs[0].asset)
        self.assertEqual(jobs[0].params, {"url": "https://x.com/a/status/1", "start_s": 60.0, "end_s": 120.0})

    def test_rules(self):
        with self.assertRaises(PermissionDenied):
            self.create(["https://x.com/a/status/1"], user=self.viewer)
        with self.assertRaisesRegex(JobRejected, "local network"):
            self.create(["http://192.168.0.1/v.mp4"])
        with self.assertRaisesRegex(JobRejected, "up to 10"):
            self.create([f"https://x.com/a/status/{i}" for i in range(11)])
        with self.assertRaisesRegex(JobRejected, "at least one"):
            self.create(["", "  "])
        with self.assertRaisesRegex(JobRejected, "isn't a time"):
            self.create(["https://x.com/a/status/1"], start_s="soon")
        s = SiteSettings.load()
        s.allow_url_import = False
        s.save()
        with self.assertRaisesRegex(JobRejected, "turned off"):
            self.create(["https://x.com/a/status/1"])
        self.assertFalse(Job.objects.filter(type=Job.FETCH).exists())

    def _job(self):
        return Job.objects.create(project=self.project, type=Job.FETCH, created_by=self.owner,
                                  params={"url": INFO["webpage_url"], "start_s": None, "end_s": None})

    def test_task_adds_the_video_to_the_project(self):
        job = self._job()
        with fake_ytdlp(INFO, data=mp4_bytes(seconds=2)), mock.patch("vision.fetch._resolve", PUBLIC):
            run_fetch(str(job.pk))
        job.refresh_from_db()
        self.assertEqual(job.status, Job.DONE, job.error)
        asset = MediaAsset.objects.get(pk=job.result["asset_id"])
        self.assertEqual(asset.project, self.project)
        self.assertEqual(asset.kind, "video")
        self.assertEqual(asset.original_name, "Convoy on the M6 [1790000000000000000].mp4")
        self.assertEqual(asset.uploaded_by, self.owner)
        self.assertEqual(asset.metadata["source"]["webpage_url"], INFO["webpage_url"])
        self.assertIn("codec", asset.metadata)  # the ffprobe details are kept too
        self.assertEqual(len(asset.sha256), 64)
        self.assertFalse((Path(TMP) / "tmp" / f"fetch-{job.pk}").exists())

        self.client.force_login(self.owner)
        page = self.client.get(reverse("assets:detail", args=[asset.pk])).content.decode()
        self.assertIn("Downloaded", page)
        self.assertIn(INFO["webpage_url"], page)
        self.assertIn("Some Account", page)
        page = self.client.get(reverse("jobs:detail", args=[job.pk])).content.decode()
        self.assertIn("Open the video and analyse it", page)
        page = self.client.get(reverse("projects:detail", args=[self.project.pk])).content.decode()
        self.assertIn("Convoy on the M6", page)

    def test_task_rejects_files_that_fail_validation(self):
        job = self._job()
        with fake_ytdlp(INFO, data=b"not a video at all" * 100), mock.patch("vision.fetch._resolve", PUBLIC):
            run_fetch(str(job.pk))
        job.refresh_from_db()
        self.assertEqual(job.status, Job.FAILED)
        self.assertTrue(job.error)
        self.assertFalse(MediaAsset.objects.exists())

    def test_task_reports_site_errors(self):
        job = self._job()
        with fake_ytdlp(error="ERROR: [twitter] 1: This tweet is private"), \
                mock.patch("vision.fetch._resolve", PUBLIC):
            run_fetch(str(job.pk))
        job.refresh_from_db()
        self.assertEqual(job.status, Job.FAILED)
        self.assertIn("logged-in accounts", job.message)
        self.client.force_login(self.owner)
        self.assertContains(self.client.get(reverse("jobs:detail", args=[job.pk])), "logged-in accounts")

    def test_fetch_jobs_are_not_analysis_runs(self):
        self._job()
        from jobs.export import select

        export = Job.objects.create(project=self.project, type=Job.EXPORT, created_by=self.owner, params={})
        Job.objects.filter(type=Job.FETCH).update(status=Job.DONE)
        self.assertEqual(select(export)[1], [])


@override_settings(MEDIA_ROOT=TMP, UPLOAD_TMP_DIR=Path(TMP) / "tmp")
class FetchViewTests(TestCase):
    def setUp(self):
        User = get_user_model()
        self.owner = User.objects.create_user("owner", password="pw-123456")
        self.staff = User.objects.create_user("staff", password="pw-123456", is_staff=True)
        self.viewer = User.objects.create_user("viewer", password="pw-123456")
        self.project = Project.objects.create(name="P", owner=self.owner)
        ProjectMember.objects.create(project=self.project, user=self.viewer, role="viewer")
        ProjectMember.objects.create(project=self.project, user=self.staff, role="editor")

    def enable(self, on=True):
        s = SiteSettings.load()
        s.allow_url_import = on
        s.save()

    def post(self, user, **data):
        self.client.force_login(user)
        with mock.patch("jobs.tasks.run_fetch.delay") as delay, mock.patch("vision.fetch._resolve", PUBLIC):
            delay.return_value.id = "c1"
            return self.client.post(reverse("assets:upload-url", args=[self.project.pk]), data, follow=True)

    def test_form_only_when_enabled(self):
        url = reverse("projects:detail", args=[self.project.pk])
        self.client.force_login(self.owner)
        self.assertNotContains(self.client.get(url), "add videos from links")
        self.client.force_login(self.staff)
        self.assertContains(self.client.get(url), "Adding videos from links")
        self.enable()
        self.client.force_login(self.owner)
        self.assertContains(self.client.get(url), "Or add videos from links")

    def test_post_starts_downloads(self):
        self.enable()
        r = self.post(self.owner, urls="https://x.com/a/status/1\nhttps://vimeo.com/2\n", start="", end="")
        self.assertContains(r, "Downloading 2 videos")
        self.assertEqual(Job.objects.filter(type=Job.FETCH).count(), 2)

    def test_post_refused(self):
        r = self.post(self.owner, urls="https://x.com/a/status/1")
        self.assertContains(r, "turned off")
        self.enable()
        r = self.post(self.owner, urls="http://127.0.0.1/x")
        self.assertContains(r, "isn&#x27;t allowed")
        self.client.force_login(self.viewer)
        r = self.client.post(reverse("assets:upload-url", args=[self.project.pk]), {"urls": "https://x.com/a/status/1"})
        self.assertIn(r.status_code, (403, 404))
        self.assertFalse(Job.objects.filter(type=Job.FETCH).exists())

    def test_api(self):
        self.enable()
        self.client.force_login(self.owner)
        with mock.patch("jobs.tasks.run_fetch.delay") as delay, mock.patch("vision.fetch._resolve", PUBLIC):
            delay.return_value.id = "c1"
            r = self.client.post(f"/api/projects/{self.project.pk}/assets/from-url",
                                 {"urls": ["https://x.com/a/status/1"], "start": "0:10", "end": "0:40"},
                                 content_type="application/json")
            self.assertEqual(r.status_code, 202, r.content)
            self.assertEqual(r.json()[0]["url"], "https://x.com/a/status/1")
            r = self.client.post(f"/api/projects/{self.project.pk}/assets/from-url", {"urls": ["file:///etc/passwd"]},
                                 content_type="application/json")
            self.assertEqual(r.status_code, 400)
