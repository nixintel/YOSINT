"""Where live frames come from. Each source opens a cv2.VideoCapture; refresh() runs before every (re)connect.

UrlSource: stream URLs (RTSP/HTTP). StreamSiteSource: YouTube/Twitch pages, resolved to an expiring HLS URL before
each connect. UsbSource: a webcam on a Linux host (/dev/videoN).
"""

from __future__ import annotations

import os
from urllib.parse import urlsplit

from .probe import PROTOCOL_WHITELIST, probe

# OpenCV's pip wheel bundles its own ffmpeg + OpenSSL, which looks for trusted certificates in a build-time path
# that doesn't exist here: every https stream then fails with "certificate verify failed". Point it at the
# system bundle (only if nothing else has been configured).
SYSTEM_CA_BUNDLE = "/etc/ssl/certs/ca-certificates.crt"

OPEN_TIMEOUT_MS = 15000
READ_TIMEOUT_MS = 15000


OFFLINE_RETRY_S = 60.0


class SourceOffline(Exception):
    """Raised by refresh(): nothing to connect to right now (a channel that isn't live). Not an error: the reader
    shows the camera as `state` and checks again after `retry_s`."""

    def __init__(self, message: str, state: str = "offline", retry_s: float = OFFLINE_RETRY_S):
        super().__init__(message)
        self.state, self.retry_s = state, retry_s


BLOCKED_RETRY_S = 600.0  # a site rate-limiting us: asking again every minute only extends the block


class Source:
    # True: frames can arrive faster than real time, so the reader plays them at the stream's own fps. Files decode
    # as fast as the CPU allows; HLS (YouTube/Twitch, .m3u8) arrives in 2-6 s chunks that decode in a burst, then
    # nothing until the next chunk. Unpaced, the detector would get one frame per chunk.
    paced = False

    def open(self):
        raise NotImplementedError

    def refresh(self) -> None:
        """Called before every connect attempt (e.g. to re-resolve an expiring URL)."""

    def diagnose(self) -> str:
        """After a failed connect: a readable reason, or ''."""
        return ""


def _escape_opt(value: str) -> str:
    # OpenCV parses OPENCV_FFMPEG_CAPTURE_OPTIONS with av_dict_parse_string(";", "|"): escape what it treats
    # as special so a header value with '|' or quotes survives.
    return "".join("\\" + c if c in "\\|'\"" else c for c in value)


class UrlSource(Source):
    def __init__(self, url: str, headers: str = "", secrets=()):
        self.url = url          # may contain credentials: keep it out of logs and errors
        self.headers = headers  # CRLF-separated, as from probe.headers_blob()
        self.secrets = tuple(secrets)

    @property
    def paced(self) -> bool:
        return urlsplit(self.url).path.lower().endswith(".m3u8")

    def capture_options(self) -> str:
        scheme = urlsplit(self.url).scheme.lower()
        opts = [("protocol_whitelist", PROTOCOL_WHITELIST)]
        if scheme in ("rtsp", "rtsps"):
            opts.append(("rtsp_transport", "tcp"))
        elif self.headers:
            opts.append(("headers", self.headers))
        return "|".join(f"{k};{_escape_opt(v)}" for k, v in opts)

    def open(self):
        import cv2

        # Read by OpenCV on every open. Process-wide, which is why each camera runs in its own process.
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = self.capture_options()
        if os.path.exists(SYSTEM_CA_BUNDLE):
            os.environ.setdefault("SSL_CERT_FILE", SYSTEM_CA_BUNDLE)
        return cv2.VideoCapture(self.url, cv2.CAP_FFMPEG,
                                [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, OPEN_TIMEOUT_MS,
                                 cv2.CAP_PROP_READ_TIMEOUT_MSEC, READ_TIMEOUT_MS])

    def diagnose(self) -> str:
        r = probe(self.url, self.headers, timeout_s=20, secrets=self.secrets)
        return "" if r.ok else r.error


class StreamSiteSource(UrlSource):
    """A YouTube or Twitch live page. The stream URL behind it is signed and expires, so refresh() asks the site
    again before every connect, which also notices when the channel goes offline."""

    paced = True  # always HLS

    def __init__(self, page_url: str, resolver=None):
        super().__init__("", "")
        self.page_url = page_url
        self.title = ""
        self._resolve = resolver

    def refresh(self) -> None:
        from .sites import BLOCKED, NOT_LIVE, OFFLINE, SiteError, resolve

        try:
            r = (self._resolve or resolve)(self.page_url)
        except SiteError as exc:
            self.url = ""
            if exc.kind == OFFLINE:
                raise SourceOffline(str(exc)) from None
            if exc.kind == BLOCKED:
                raise SourceOffline(str(exc), state="error", retry_s=BLOCKED_RETRY_S) from None
            if exc.kind == NOT_LIVE:  # a watch?v= page whose broadcast ended: it may never come back, keep checking
                raise SourceOffline("The live stream has ended.") from None
            raise RuntimeError(str(exc)) from None
        self.url, self.headers, self.title = r.url, r.headers, r.title

    def diagnose(self) -> str:
        return super().diagnose() if self.url else ""


class UsbSource(Source):
    """A webcam plugged into a Linux host and passed into the streams container (./setup.sh --usb). Asks for
    MJPEG at the given size: raw (YUYV) 720p over USB 2 often manages only a few frames a second."""

    def __init__(self, path: str, size: tuple[int, int] = (1280, 720), fps: int = 30):
        from .usb import is_device_path

        if not is_device_path(path):
            raise ValueError("Not a webcam device path.")
        self.path, self.size, self.fps = path, size, fps

    def open(self):
        import cv2

        cap = cv2.VideoCapture(self.path, cv2.CAP_V4L2)
        if cap.isOpened():  # the driver picks the nearest mode it supports
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.size[0])
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.size[1])
            cap.set(cv2.CAP_PROP_FPS, self.fps)
        return cap

    def diagnose(self) -> str:
        if not os.path.exists(self.path):
            return (f"{self.path} isn't visible inside the streams container. On Linux, run ./setup.sh --usb so "
                    "Docker passes the webcam in, then restart. Docker Desktop (Windows/macOS) can't pass webcams "
                    "in: use tools/webcam-relay instead.")
        if not os.access(self.path, os.R_OK | os.W_OK):
            return (f"Permission denied on {self.path}: the container isn't in the device's group. Run "
                    "./setup.sh --usb again, then docker compose up -d.")
        return (f"{self.path} is there but sent no picture. Is another program, or another camera in YOSINT, "
                "using it? Unplugging it can also renumber devices: check the device list on the camera form.")


class FileSource(Source):
    """A video file played in real time, looping. For tests and demos only: never offered in the UI."""

    paced = True

    def __init__(self, path: str):
        self.path = str(path)

    def open(self):
        import cv2

        return cv2.VideoCapture(self.path)
