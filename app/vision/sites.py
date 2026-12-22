"""YouTube and Twitch live streams: turn a page URL into a stream URL ffmpeg can read.

A page like youtube.com/@channel/live or twitch.tv/name is a web page, not a video stream. yt-dlp asks the site for
the stream behind it and returns an HLS (.m3u8) URL. That URL is signed and expires (YouTube: ~6 h), so it is
resolved again before every connect and never stored.

No Django imports. yt-dlp is imported lazily, through vision/ytdlp.py, which picks the newest installed copy.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from urllib.parse import urlsplit, urlunsplit

from .probe import UrlError, check_url
from .ytdlp import load as load_ytdlp

SITE_HOSTS = {
    "youtube.com": "YouTube", "www.youtube.com": "YouTube", "m.youtube.com": "YouTube", "youtu.be": "YouTube",
    "twitch.tv": "Twitch", "www.twitch.tv": "Twitch", "m.twitch.tv": "Twitch",
}
# yt-dlp may only use these extractors: no generic fallback that would fetch any URL for us.
# (youtube:tab handles channel URLs such as /@name/live and hands over to youtube.)
ALLOWED_EXTRACTORS = ["youtube", "youtube:tab", "twitch:stream"]
LIVE_EXTRACTORS = {"Youtube", "TwitchStream"}
# 720p is plenty: YOLO looks at 640 px anyway, and decoding 1080p60 costs CPU for nothing.
FORMAT = "best[height<=720][protocol^=m3u8]/best[height<=720]/best"

OFFLINE, NOT_LIVE, UNSUPPORTED, FAILED, BLOCKED = "offline", "not_live", "unsupported", "failed", "blocked"
BLOCKED_MESSAGE = ("YouTube is refusing requests from this server for now (too many requests: it asked to confirm "
                   "it isn't a bot). This usually clears by itself within an hour or so; the camera waits 10 minutes "
                   "between tries so it doesn't make it worse.")
_BLOCK_HINTS = ("not a bot", "http error 429", "too many requests")

_OFFLINE_HINTS = ("not currently live", "is offline", "will begin", "premieres in", "scheduled", "upcoming")
_ERROR_PREFIX = re.compile(r"^(?:ERROR:\s*)?(?:\[[^\]]+\]\s*)?(?:[\w@./-]+:\s+)?")


class SiteError(Exception):
    def __init__(self, kind: str, message: str):
        super().__init__(message)
        self.kind = kind


@dataclass
class Resolved:
    url: str            # the HLS URL: signed, expires, never store or log it
    headers: str        # CRLF-separated headers ffmpeg must send (yt-dlp's User-Agent etc.)
    title: str = ""
    site: str = ""
    height: int | None = None
    extra: dict = field(default_factory=dict)


def site_of(url: str) -> str:
    """'YouTube' / 'Twitch' if the URL is one of their pages, else ''."""
    try:
        host = (urlsplit((url or "").strip()).hostname or "").lower()
    except ValueError:
        return ""
    return SITE_HOSTS.get(host, "")


def check_page_url(url: str) -> str:
    """Validate a YouTube/Twitch page URL and return it tidied (https, no fragment). Raises UrlError."""
    url = (url or "").strip()
    parts = urlsplit(url)
    if parts.scheme.lower() not in ("http", "https") or not site_of(url):
        raise UrlError("Only YouTube and Twitch live stream pages are supported.")
    if parts.username or parts.password or parts.port:
        raise UrlError("A YouTube or Twitch URL shouldn't have a login or port in it.")
    if len(url) > 500 or any(c.isspace() for c in url):
        raise UrlError("That doesn't look like a URL (it is too long or contains spaces).")
    return urlunsplit(("https", parts.netloc.lower(), parts.path or "/", parts.query, ""))


class _Quiet:
    """yt-dlp prints errors to stderr even with quiet=True. This logger keeps them off stderr but remembers
    warnings and errors: with ignore_no_formats_error some failures (a bot check) only show up here."""

    def __init__(self):
        self.messages: list[str] = []

    def debug(self, msg):
        pass

    info = debug

    def warning(self, msg):
        self.messages.append(str(msg))

    error = warning

    def blocked(self) -> bool:
        return any(h in m.lower() for m in self.messages for h in _BLOCK_HINTS)


def _clean_message(text: str) -> str:
    first = (str(text) or "").strip().splitlines()[0] if str(text).strip() else ""
    return _ERROR_PREFIX.sub("", first, count=1).strip()[:300]


def resolve(page_url: str, timeout_s: float = 20.0) -> Resolved:
    """Ask the site for the live stream behind a page. Raises SiteError (kind = OFFLINE, NOT_LIVE, UNSUPPORTED or
    FAILED) with a message a user can act on."""
    url = check_page_url(page_url)
    try:
        yt_dlp = load_ytdlp()
    except ImportError as exc:
        raise SiteError(FAILED, "yt-dlp is not installed on this server.") from exc

    quiet = _Quiet()
    opts = {
        "logger": quiet, "quiet": True, "no_warnings": True, "skip_download": True, "noplaylist": True,
        "allowed_extractors": ALLOWED_EXTRACTORS, "format": FORMAT, "socket_timeout": timeout_s,
        # a recorded video has no live formats: report it as "not live" instead of "format not available"
        "ignore_no_formats_error": True,
    }
    try:
        info = yt_dlp.YoutubeDL(opts).extract_info(url, download=False)
    except Exception as exc:  # yt_dlp.utils.DownloadError and friends
        msg = _clean_message(exc)
        low = msg.lower()
        if quiet.blocked() or any(h in low for h in _BLOCK_HINTS):
            raise SiteError(BLOCKED, BLOCKED_MESSAGE) from None
        if any(h in low for h in _OFFLINE_HINTS):
            raise SiteError(OFFLINE, "The channel isn't live right now.") from None
        if "no suitable extractor" in low or "unsupported url" in low:
            raise SiteError(UNSUPPORTED, "That isn't a YouTube or Twitch live stream page. Use the page of the "
                                         "live stream or the channel, e.g. youtube.com/@name/live or "
                                         "twitch.tv/name.") from None
        if "404" in low or "does not exist" in low:
            raise SiteError(FAILED, "That page doesn't exist (404). Check the URL.") from None
        raise SiteError(FAILED, f"The site said: {msg}" if msg else "The site didn't return a stream.") from None

    if not info or info.get("extractor_key") not in LIVE_EXTRACTORS:
        raise SiteError(UNSUPPORTED, "That page isn't a single live stream. Use the page of the live stream or the "
                                     "channel, e.g. youtube.com/@name/live or twitch.tv/name.")
    status = info.get("live_status") or ("is_live" if info.get("is_live") else "")
    if not status and not info.get("formats") and not info.get("url"):
        # the site answered but said nothing about the video: a bot check or an outage, not "not live"
        if quiet.blocked():
            raise SiteError(BLOCKED, BLOCKED_MESSAGE)
        raise SiteError(FAILED, "The site didn't return any information about that stream. Try again later.")
    if status in ("is_upcoming",):
        raise SiteError(OFFLINE, "The live stream hasn't started yet.")
    if status != "is_live":
        raise SiteError(NOT_LIVE, "That's a recorded video, not a live stream. To analyse it, download it and "
                                  "upload the file to the project instead.")
    stream = info.get("url")
    if not stream:
        raise SiteError(FAILED, "The site didn't offer a stream format this server can read.")
    try:
        if urlsplit(stream).scheme.lower() != "https":
            raise UrlError("not https")
        check_url(stream, max_len=16384)  # signed YouTube URLs run past 1000 characters
    except UrlError:
        raise SiteError(FAILED, "The site returned a stream address that isn't allowed.") from None
    headers = "".join(f"{k}: {v}\r\n" for k, v in (info.get("http_headers") or {}).items()
                      if k and v and "\r" not in str(v) and "\n" not in str(v))
    return Resolved(url=stream, headers=headers, title=str(info.get("title") or "")[:200],
                    site=site_of(url), height=info.get("height"))
