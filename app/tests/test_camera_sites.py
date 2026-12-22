"""YouTube / Twitch live cameras. yt-dlp is faked, so these never touch the network.

    docker compose run --rm web python manage.py test tests.test_camera_sites
"""

import importlib.util
import json
import sys
import time
import unittest
from types import SimpleNamespace
from unittest import mock

from django.contrib.auth import get_user_model
from django.test import SimpleTestCase, TestCase
from django.urls import reverse

from cameras.models import Camera
from cameras.services import test_connection as run_connection_test
from mlmodels.models import MLModel
from projects.models import Project
from sitesettings.models import SiteSettings
from vision.probe import ProbeResult, UrlError
from vision.sites import (ALLOWED_EXTRACTORS, BLOCKED, FAILED, NOT_LIVE, OFFLINE, UNSUPPORTED, Resolved, SiteError,
                          check_page_url, resolve, site_of)
from vision.sources import SourceOffline, StreamSiteSource

HAS_CV2 = importlib.util.find_spec("cv2") is not None

LIVE_INFO = {"extractor_key": "Youtube", "live_status": "is_live", "is_live": True, "title": "Harbour cam",
             "url": "https://manifest.googlevideo.com/api/manifest/hls_playlist/expire/1/x/index.m3u8",
             "height": 720, "http_headers": {"User-Agent": "Mozilla/5.0", "Accept": "*/*"}}


class DownloadError(Exception):
    pass


def fake_ytdlp(info=None, error=None, calls=None, log=()):
    """A stand-in yt_dlp module: extract_info returns `info` or raises DownloadError(error), after sending the
    `log` messages to the logger (as yt-dlp reports a bot check when formats are optional)."""

    class YoutubeDL:
        def __init__(self, opts):
            self.opts = opts
            if calls is not None:
                calls.append(opts)

        def extract_info(self, url, download=False):
            assert download is False
            for m in log:
                self.opts["logger"].error(m)
            if error:
                raise DownloadError(error)
            return info

    return mock.patch("vision.sites.load_ytdlp", return_value=SimpleNamespace(YoutubeDL=YoutubeDL))


class SiteUrlTests(SimpleTestCase):
    def test_site_of(self):
        self.assertEqual(site_of("https://www.youtube.com/@harbour/live"), "YouTube")
        self.assertEqual(site_of("https://youtu.be/abc"), "YouTube")
        self.assertEqual(site_of("https://www.twitch.tv/somebody"), "Twitch")
        self.assertEqual(site_of("https://vimeo.com/1"), "")
        self.assertEqual(site_of("https://youtube.com.evil.example/x"), "")
        self.assertEqual(site_of("rtsp://192.168.1.2/x"), "")

    def test_check_page_url(self):
        self.assertEqual(check_page_url("http://WWW.Twitch.tv/name#chat"), "https://www.twitch.tv/name")
        for bad in ("https://vimeo.com/1", "ftp://youtube.com/x", "https://user:pw@youtube.com/x",
                    "https://youtube.com:8443/x"):
            with self.assertRaises(UrlError, msg=bad):
                check_page_url(bad)


class ResolveTests(SimpleTestCase):
    def test_live_stream(self):
        calls = []
        with fake_ytdlp(LIVE_INFO, calls=calls):
            r = resolve("https://www.youtube.com/@harbour/live")
        self.assertEqual(r.url, LIVE_INFO["url"])
        self.assertEqual(r.title, "Harbour cam")
        self.assertEqual(r.site, "YouTube")
        self.assertIn("User-Agent: Mozilla/5.0\r\n", r.headers)
        # yt-dlp may only use the YouTube/Twitch extractors: no generic "fetch any URL" fallback
        self.assertEqual(calls[0]["allowed_extractors"], ALLOWED_EXTRACTORS)
        self.assertNotIn("generic", calls[0]["allowed_extractors"])

    def assertKind(self, kind, **fake):
        with fake_ytdlp(**fake), self.assertRaises(SiteError) as cm:
            resolve("https://www.twitch.tv/somebody")
        self.assertEqual(cm.exception.kind, kind, str(cm.exception))
        return str(cm.exception)

    def test_failures(self):
        self.assertKind(OFFLINE, error="ERROR: [twitch:stream] somebody: The channel is not currently live")
        self.assertKind(OFFLINE, info={**LIVE_INFO, "live_status": "is_upcoming", "is_live": False})
        msg = self.assertKind(NOT_LIVE, info={**LIVE_INFO, "live_status": "not_live", "is_live": False, "url": None})
        self.assertIn("upload", msg)
        self.assertKind(NOT_LIVE, info={**LIVE_INFO, "live_status": "post_live", "is_live": False})
        self.assertKind(UNSUPPORTED, error="ERROR: No suitable extractor found for URL https://www.twitch.tv/videos/1")
        self.assertKind(UNSUPPORTED, info={**LIVE_INFO, "extractor_key": "Generic"})
        self.assertKind(FAILED, info={**LIVE_INFO, "url": None})
        self.assertKind(FAILED, error="ERROR: [youtube:tab] @nope/live: Unable to download API page: HTTP Error 404")
        # the stream address must itself be a safe https URL
        self.assertKind(FAILED, info={**LIVE_INFO, "url": "http://manifest.example/x.m3u8"})
        self.assertKind(FAILED, info={**LIVE_INFO, "url": "https://127.0.0.1/x.m3u8"})
        self.assertKind(FAILED, info={**LIVE_INFO, "url": "file:///etc/passwd"})

    def test_long_signed_stream_url(self):  # real YouTube manifest URLs are ~1500 characters
        long_url = "https://manifest.googlevideo.com/api/manifest/hls_playlist/" + "sig/" + "a" * 1500 + "/index.m3u8"
        with fake_ytdlp({**LIVE_INFO, "url": long_url}):
            self.assertEqual(resolve("https://www.youtube.com/@harbour/live").url, long_url)

    def test_rate_limited_is_not_called_a_recording(self):
        bot = "ERROR: [youtube] abc: Sign in to confirm you\u2019re not a bot. Use --cookies-from-browser"
        empty = {"extractor_key": "Youtube", "title": "Harbour", "formats": []}  # what a bot check returns
        msg = self.assertKind(BLOCKED, info=empty, log=["WARNING: Unable to download webpage: HTTP Error 429", bot])
        self.assertIn("refusing requests", msg)
        self.assertKind(BLOCKED, error=bot)
        self.assertKind(FAILED, info=empty)  # no information and no bot check: don't guess "not live"

    def test_site_message_without_ytdlp_noise(self):
        msg = self.assertKind(FAILED, error="ERROR: [youtube] abc123: Sign in to confirm your age")
        self.assertEqual(msg, "The site said: Sign in to confirm your age")

    def test_header_injection_dropped(self):
        with fake_ytdlp({**LIVE_INFO, "http_headers": {"User-Agent": "x\r\nEvil: 1", "Accept": "*/*"}}):
            r = resolve("https://www.youtube.com/@harbour/live")
        self.assertEqual(r.headers, "Accept: */*\r\n")

    def test_rejects_other_sites_before_asking(self):
        with fake_ytdlp(LIVE_INFO), self.assertRaises(UrlError):
            resolve("https://example.com/live")


class StreamSiteSourceTests(SimpleTestCase):
    def test_refresh_resolves_every_time(self):
        n = []

        def resolver(url):
            n.append(url)
            return Resolved(url=f"https://cdn.example/{len(n)}.m3u8", headers="A: b\r\n", title="T")

        src = StreamSiteSource("https://www.twitch.tv/somebody", resolver=resolver)
        src.refresh()
        self.assertEqual(src.url, "https://cdn.example/1.m3u8")
        src.refresh()  # expired URLs: a reconnect always asks again
        self.assertEqual(src.url, "https://cdn.example/2.m3u8")
        self.assertIn("headers;A: b", src.capture_options())
        self.assertTrue(src.paced)  # HLS arrives in bursts: the reader plays it in real time

    def test_only_hls_urls_are_paced(self):
        from vision.sources import UrlSource

        self.assertTrue(UrlSource("https://cdn.example/live/index.m3u8?t=1").paced)
        self.assertFalse(UrlSource("rtsp://10.0.0.5/s1").paced)
        self.assertFalse(UrlSource("http://cam.local/video.mjpg").paced)

    def test_offline_and_errors(self):
        def raising(kind):
            def resolver(url):
                raise SiteError(kind, "boom")
            return resolver

        for kind in (OFFLINE, NOT_LIVE):
            with self.assertRaises(SourceOffline):
                StreamSiteSource("https://www.twitch.tv/x", resolver=raising(kind)).refresh()
        with self.assertRaises(SourceOffline) as cm:  # rate-limited: wait 10 minutes, shown as an error
            StreamSiteSource("https://www.youtube.com/x", resolver=raising(BLOCKED)).refresh()
        self.assertEqual((cm.exception.state, cm.exception.retry_s), ("error", 600.0))
        src = StreamSiteSource("https://www.twitch.tv/x", resolver=raising(FAILED))
        with self.assertRaisesRegex(RuntimeError, "boom"):
            src.refresh()
        self.assertEqual(src.diagnose(), "")  # nothing resolved, so nothing to probe


@unittest.skipUnless(HAS_CV2, "worker-only test (needs OpenCV)")
class OfflineReaderTests(SimpleTestCase):
    def test_reader_reports_offline(self):
        from vision.stream import OFFLINE as READER_OFFLINE
        from vision.stream import FrameReader

        def resolver(url):
            raise SiteError(OFFLINE, "The channel isn't live right now.")

        reader = FrameReader(StreamSiteSource("https://www.twitch.tv/x", resolver=resolver))
        reader.start()
        try:
            deadline = time.time() + 5
            while reader.state != READER_OFFLINE and time.time() < deadline:
                time.sleep(0.05)
            self.assertEqual(reader.state, READER_OFFLINE)
            self.assertEqual(reader.error, "The channel isn't live right now.")
        finally:
            reader.stop()
            reader.join(5)
        self.assertFalse(reader.is_alive())  # stop() interrupts the minute-long offline wait


class SiteCameraWebTests(TestCase):
    def setUp(self):
        self.alice = get_user_model().objects.create_user("alice", password="pw-123456!")
        self.project = Project.objects.create(owner=self.alice, name="Harbour")
        self.model = MLModel.objects.create(name="COCO", bundled_name="yolo26n.pt", task="detect", status="ready",
                                            class_names={"0": "person", "8": "boat"})
        s = SiteSettings.load()
        s.allow_cameras = True
        s.save()
        self.client.force_login(self.alice)

    def form(self, **kw):
        data = {"name": "Harbour", "url": "https://www.youtube.com/@harbour/live", "model_id": str(self.model.pk),
                "classes": ["8"], "conf": "0.4", "imgsz": "640", "sample_fps": "2", "min_hits": "3", "window": "5",
                "cooldown_s": "60", "pre_s": "5", "post_s": "5"}
        data.update(kw)
        return data

    def test_youtube_url_makes_a_site_camera_without_secrets(self):
        r = self.client.post(reverse("cameras:create", args=[self.project.pk]),
                             self.form(username="bob", password="pw", headers="X-A: 1"))
        self.assertEqual(r.status_code, 302, r.content.decode()[:2000])
        cam = Camera.objects.get()
        self.assertEqual(cam.kind, Camera.SITE)
        self.assertEqual(cam.url, "https://www.youtube.com/@harbour/live")
        self.assertEqual(cam.username, "")
        self.assertEqual(cam.get_secrets(), {})
        self.assertEqual(cam.site_name, "YouTube")
        page = self.client.get(reverse("cameras:detail", args=[cam.pk])).content.decode()
        self.assertIn("YouTube live", page)

        # switching it to an RTSP URL makes it a normal camera again
        r = self.client.post(reverse("cameras:edit", args=[cam.pk]), self.form(url="rtsp://10.0.0.5/s1"))
        self.assertEqual(r.status_code, 302)
        cam.refresh_from_db()
        self.assertEqual(cam.kind, Camera.URL)

    def test_other_video_sites_rejected(self):
        r = self.client.post(reverse("cameras:create", args=[self.project.pk]),
                             self.form(url="https://www.youtube.com:8443/@harbour/live"))
        self.assertEqual(r.status_code, 200)
        self.assertFalse(Camera.objects.exists())

    def test_api_create(self):
        r = self.client.post("/api/cameras", json.dumps({"project_id": str(self.project.pk), "name": "T",
                                                         "url": "https://www.twitch.tv/somebody"}),
                             content_type="application/json")
        self.assertEqual(r.status_code, 201, r.content)
        self.assertEqual(r.json()["kind"], "site")

    def test_connection_test(self):
        url = reverse("cameras:test", args=[self.project.pk])
        with mock.patch("vision.sites.resolve", return_value=Resolved(url="https://cdn.example/x.m3u8",
                                                                      headers="A: b\r\n", title="Harbour")), \
             mock.patch("vision.probe.probe", return_value=ProbeResult(True, jpeg=b"\xff\xd8x")) as probe:
            r = self.client.post(url, {"url": "https://www.youtube.com/@harbour/live"})
        self.assertTrue(r.json()["ok"])
        self.assertEqual(r.json()["title"], "Harbour")
        self.assertEqual(probe.call_args.args[:2], ("https://cdn.example/x.m3u8", "A: b\r\n"))

        with mock.patch("vision.sites.resolve", side_effect=SiteError(OFFLINE, "The channel isn't live right now.")):
            r = self.client.post(url, {"url": "https://www.twitch.tv/somebody"})
        self.assertEqual(r.json(), {"ok": False, "kind": "offline", "error": "The channel isn't live right now."})

    def test_service_reports_unreadable_stream(self):
        with mock.patch("vision.sites.resolve", return_value=Resolved(url="https://cdn.example/x", headers="")), \
             mock.patch("vision.probe.probe", return_value=ProbeResult(False, kind="other", error="raw")):
            res = run_connection_test("https://www.twitch.tv/x", "", "", "", "")
        self.assertFalse(res.ok)
        self.assertIn("no picture", res.error)

    def test_worker_picks_site_source(self):
        from cameras import worker

        cam = Camera.objects.create(project=self.project, name="T", kind=Camera.SITE,
                                    url="https://www.twitch.tv/somebody", model=self.model)
        seen = {}

        def fake_run_camera(source, cfg, *a, **kw):
            seen["source"] = source

        with mock.patch.dict(sys.modules, {"vision.stream": _fake_stream_module(fake_run_camera)}):
            worker.run(str(cam.pk), lambda: True, model=object())
        self.assertIsInstance(seen["source"], StreamSiteSource)
        self.assertEqual(seen["source"].page_url, "https://www.twitch.tv/somebody")


def _fake_stream_module(run_camera):
    """vision.stream imports cv2; the web image has none, so give worker.run a stand-in."""
    class CameraConfig:
        def __init__(self, **kw):
            self.__dict__.update(kw)

    return SimpleNamespace(LIVE="live", CameraConfig=CameraConfig, run_camera=run_camera, write_jpeg=None)
