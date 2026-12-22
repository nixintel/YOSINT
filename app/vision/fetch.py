"""Download a video from a web page (X, TikTok, Telegram, YouTube, a direct .mp4 link...) with yt-dlp.

Used by the "add from URL" option on a project: the downloaded file then goes through the same validation as an
upload. Unlike cameras (vision/sites.py), any site yt-dlp knows is allowed, so the server fetches URLs that users
type. Two guards against pointing it at internal machines (SSRF):
  * the page's host must resolve only to public addresses (no localhost, LAN, cloud metadata...);
  * the same check runs again on the page yt-dlp ended up on and on every media URL it is about to download,
    which catches redirects to internal hosts.

No Django imports. yt-dlp is imported lazily, through vision/ytdlp.py, which picks the newest installed copy.
"""

from __future__ import annotations

import ipaddress
import re
import socket
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

from .sites import _BLOCK_HINTS, _clean_message, _Quiet
from .ytdlp import load as load_ytdlp

MAX_URL_LEN = 2000
# Browser-friendly first: H.264 + AAC in MP4 plays everywhere and decodes fast; 1080p is plenty for YOLO.
FORMAT = "bv*+ba/b"
FORMAT_SORT = ["res:1080", "vcodec:h264", "acodec:aac", "ext:mp4:m4a"]
# Remux whatever arrives into a container the upload validation accepts (keeps the streams, no re-encode).
REMUX = "mp4>mp4/mov>mov/webm>webm/mkv>mkv/mp4"
BLOCKED_MESSAGE = ("The site is refusing requests from this server for now (too many requests, or it asked to "
                   "confirm it isn't a bot). This usually clears by itself within an hour or so.")


class FetchError(Exception):
    """A user-facing reason the URL could not be downloaded."""


class Cancelled(Exception):
    pass


@dataclass
class Fetched:
    path: Path            # the downloaded file
    original_name: str    # "<title> [<id>].<ext>", safe as a file name
    source: dict = field(default_factory=dict)  # provenance, stored in the asset's metadata


def _resolve(host: str) -> list[str]:
    try:
        return sorted({ai[4][0] for ai in socket.getaddrinfo(host, None, proto=socket.IPPROTO_TCP)})
    except (socket.gaierror, UnicodeError):
        return []


def check_public_host(host: str, resolve=_resolve) -> None:
    """Raise FetchError unless every address of `host` is a public (globally routable) one."""
    host = (host or "").strip().rstrip(".").lower()
    if not host:
        raise FetchError("The URL needs a host name.")
    if host == "localhost" or host.endswith((".localhost", ".local", ".internal")):
        raise FetchError("That host isn't allowed: only public websites can be downloaded from.")
    try:
        ipaddress.ip_address(host.strip("[]"))
        addrs = [host.strip("[]")]
    except ValueError:
        addrs = resolve(host)
        if not addrs:
            raise FetchError(f"Couldn't find the site '{host}'. Check the URL.")
    for a in addrs:
        try:
            ip = ipaddress.ip_address(a.split("%", 1)[0])
        except ValueError:
            raise FetchError(f"Couldn't check the address of '{host}'.") from None
        if getattr(ip, "ipv4_mapped", None):
            ip = ip.ipv4_mapped
        if not ip.is_global or ip.is_multicast:
            raise FetchError("That address isn't allowed: it points at this server, its local network or a cloud "
                             "metadata service. Only public websites can be downloaded from.")


def check_media_url(url: str, resolve=_resolve) -> str:
    """Validate a page URL typed by a user and return it tidied (no fragment). Raises FetchError."""
    url = (url or "").strip()
    if not url:
        raise FetchError("Enter the link of a video.")
    if len(url) > MAX_URL_LEN or any(c.isspace() for c in url):
        raise FetchError("That doesn't look like a link (it is too long or contains spaces).")
    parts = urlsplit(url)
    if parts.scheme.lower() not in ("http", "https"):
        raise FetchError("Use an http:// or https:// link.")
    try:
        host, port = parts.hostname, parts.port
    except ValueError:
        raise FetchError("The port in that link isn't valid.") from None
    if parts.username or parts.password:
        raise FetchError("Links with a username or password in them aren't supported.")
    if port not in (None, 80, 443):
        raise FetchError("Only links on the standard web ports (80 and 443) are supported.")
    check_public_host(host or "", resolve)
    return urlunsplit((parts.scheme.lower(), parts.netloc.lower(), parts.path or "/", parts.query, ""))


def parse_time(value) -> float | None:
    """'90', '1:30', '01:02:03', '75.5' -> seconds; '' / None -> None. Raises FetchError on nonsense."""
    s = str(value if value is not None else "").strip()
    if not s:
        return None
    if not re.fullmatch(r"\d+(?:\.\d+)?|(?:\d+:){1,2}\d{1,2}(?:\.\d+)?", s):
        raise FetchError(f"'{s}' isn't a time. Use seconds (90) or minutes:seconds (1:30).")
    total = 0.0
    for part in s.split(":"):
        total = total * 60 + float(part)
    return total


def safe_name(title: str, video_id: str, ext: str) -> str:
    base = re.sub(r"[\x00-\x1f\x7f/\\:*?\"<>|]+", " ", title or "").strip(" .") or "video"
    base = re.sub(r"\s+", " ", base)[:150]
    vid = re.sub(r"[^\w.-]+", "", video_id or "")[:40]
    return f"{base}{f' [{vid}]' if vid else ''}.{ext}"


def _error(exc, quiet: _Quiet) -> FetchError:
    msg = _clean_message(exc)
    low = msg.lower()
    if quiet.blocked() or any(h in low for h in _BLOCK_HINTS):
        return FetchError(BLOCKED_MESSAGE)
    if "unsupported url" in low or "no suitable extractor" in low:
        return FetchError("No video was found at that link. Use the page of a single video or post.")
    if any(h in low for h in ("sign in", "log in", "login", "private", "members-only", "age-restricted",
                              "confirm your age", "cookies")):
        return FetchError("The site only lets logged-in accounts download that video (it may be private, "
                          "members-only or age-restricted, or the site may want a login for every download). "
                          "Download it yourself and upload the file instead.")
    if "not available in your country" in low or "geo restrict" in low or "geo-restrict" in low:
        return FetchError("The site doesn't make that video available in this server's country.")
    if "404" in low or "not found" in low or "does not exist" in low or "removed" in low:
        return FetchError("The video wasn't found (it may have been deleted). Check the link.")
    if "requested format is not available" in low or "no video formats" in low:
        return FetchError("The page has no downloadable video.")
    return FetchError(f"The site said: {msg}" if msg else "The download failed.")


def _hosts_of(info: dict) -> list[str]:
    urls = [info.get("webpage_url"), info.get("url")]
    urls += [f.get("url") for f in info.get("requested_formats") or []]
    return [u for u in urls if u]


def _check_targets(info: dict, resolve) -> None:
    for u in _hosts_of(info):
        parts = urlsplit(u)
        if parts.scheme.lower() not in ("http", "https", ""):
            continue  # yt-dlp also uses internal pseudo-URLs; only network fetches matter here
        try:
            check_public_host(parts.hostname or "", resolve)
        except FetchError:
            raise FetchError("The site redirected the download to an address that isn't allowed.") from None


def _source(url: str, info: dict, ytdlp_version: str, section) -> dict:
    def s(key, n=300):
        v = info.get(key)
        return str(v)[:n] if v not in (None, "") else None

    ts = info.get("timestamp")
    upload = None
    if isinstance(ts, (int, float)):
        upload = datetime.fromtimestamp(ts, tz=timezone.utc).isoformat()
    elif info.get("upload_date"):
        d = str(info["upload_date"])
        upload = f"{d[:4]}-{d[4:6]}-{d[6:8]}" if len(d) == 8 else d
    page = s("webpage_url", MAX_URL_LEN)
    if page and urlsplit(page).scheme.lower() not in ("http", "https"):
        page = None
    src = {
        "url": url, "webpage_url": page or url, "site": s("extractor_key", 60), "id": s("id", 100),
        "title": s("title"), "uploader": s("uploader") or s("channel"),
        "uploader_id": s("uploader_id") or s("channel_id"), "uploader_url": None,
        "uploaded_at": upload, "description": s("description", 2000), "duration_s": info.get("duration"),
        "format": s("format", 200), "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "yt_dlp": ytdlp_version,
    }
    up = s("uploader_url", MAX_URL_LEN) or s("channel_url", MAX_URL_LEN)
    if up and urlsplit(up).scheme.lower() in ("http", "https"):
        src["uploader_url"] = up
    if section:
        src["section"] = {"start_s": section[0], "end_s": section[1]}
    return {k: v for k, v in src.items() if v is not None}


def fetch(url: str, dest_dir: Path, *, max_bytes: int, max_seconds: float, start_s: float | None = None,
          end_s: float | None = None, progress=lambda frac, msg: None, cancelled=lambda: False,
          resolve=_resolve, timeout_s: float = 30.0) -> Fetched:
    """Download the video behind `url` into dest_dir. Raises FetchError (with a message a user can act on) or
    Cancelled. start_s / end_s download only that part of the video."""
    url = check_media_url(url, resolve)
    if start_s is not None and end_s is not None and end_s <= start_s:
        raise FetchError("The end time must be after the start time.")
    try:
        yt_dlp = load_ytdlp()
    except ImportError as exc:
        raise FetchError("yt-dlp is not installed on this server.") from exc
    version = getattr(getattr(yt_dlp, "version", None), "__version__", "") or ""

    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    quiet = _Quiet()
    state = {"abort": None, "file": 0, "files": 1, "last": 0.0}

    def on_progress(d):
        # yt-dlp calls this many times a second; progress and cancel both hit the database, so once a second
        if d.get("status") == "finished":
            state["file"] += 1
            return
        if d.get("status") != "downloading":
            return
        done = d.get("downloaded_bytes") or 0
        if done > max_bytes:
            state["abort"] = f"The video is larger than the {max_bytes / 1024**2:.0f} MB upload limit."
            raise FetchError(state["abort"])
        now = time.monotonic()
        if now - state["last"] < 1.0:
            return
        state["last"] = now
        if cancelled():
            state["abort"] = "cancelled"
            raise Cancelled()
        total = d.get("total_bytes") or d.get("total_bytes_estimate") or 0
        frac = min(done / total, 1.0) if total else 0.0
        n, of = min(state["file"] + 1, state["files"]), state["files"]
        overall = ((n - 1) + frac) / of
        size = f" of {total / 1024**2:.0f} MB" if total else f", {done / 1024**2:.0f} MB so far"
        part = f" (part {n} of {of})" if of > 1 else ""
        progress(0.05 + 0.85 * overall, f"Downloading {frac * 100:.0f}%{size}{part}")

    def on_postprocess(d):
        if d.get("status") == "started":
            progress(0.92, "Joining video and audio" if d.get("postprocessor") == "Merger" else "Converting")

    opts = {
        "logger": quiet, "quiet": True, "no_warnings": True, "noprogress": True, "noplaylist": True,
        # a channel or playlist link would otherwise look up every video in it: 2 is enough to tell "several"
        "playlist_items": "1:2",
        "format": FORMAT, "format_sort": FORMAT_SORT, "merge_output_format": "mp4/mkv",
        "postprocessors": [{"key": "FFmpegVideoRemuxer", "preferedformat": REMUX}],
        "outtmpl": {"default": str(dest_dir / "media.%(ext)s")}, "paths": {"home": str(dest_dir)},
        "restrictfilenames": True, "overwrites": True, "max_filesize": max_bytes, "socket_timeout": timeout_s,
        "retries": 3, "fragment_retries": 3, "progress_hooks": [on_progress],
        "postprocessor_hooks": [on_postprocess], "writethumbnail": False, "writesubtitles": False,
        "cachedir": False,
    }
    section = None
    if start_s is not None or end_s is not None:
        section = (start_s or 0.0, end_s)

    progress(0.01, "Looking up the video")
    ydl = yt_dlp.YoutubeDL(opts)
    try:
        info = ydl.extract_info(url, download=False)
    except Exception as exc:
        raise _error(exc, quiet) from None
    if not info:
        raise FetchError(BLOCKED_MESSAGE if quiet.blocked() else "No video was found at that link.")
    if info.get("_type") in ("playlist", "multi_video"):
        entries = [e for e in (info.get("entries") or []) if e]
        if not entries:
            raise FetchError("No video was found at that link (or the site wants a login to list it). Use the "
                             "link of a single video.")
        if len(entries) > 1:
            raise FetchError("That link holds several videos (a playlist, channel or post with more than one "
                             "video). Use the link of a single video.")
        info = entries[0]
    status = info.get("live_status") or ("is_live" if info.get("is_live") else "")
    if status in ("is_live", "is_upcoming"):
        raise FetchError("That's a live stream, which never finishes downloading. Add it as a live camera "
                         "instead, or download it once it has ended.")

    duration = info.get("duration")
    if section and isinstance(duration, (int, float)):
        if section[0] >= duration:
            raise FetchError(f"The start time is after the end of the video ({duration:.0f} s).")
        section = (section[0], min(section[1], duration) if section[1] is not None else duration)
    elif section and section[1] is None:
        raise FetchError("The video's length isn't known, so give an end time too.")
    length = (section[1] - section[0]) if section else duration
    if isinstance(length, (int, float)) and length > max_seconds:
        what = "That part" if section else f"The video is {length / 60:.1f} min long, which"
        raise FetchError(f"{what} is longer than the {max_seconds / 60:.1f} min limit for videos on this server. "
                         "Download only part of it with the From and To times.")
    approx = info.get("filesize") or info.get("filesize_approx")
    if not section and isinstance(approx, (int, float)) and approx > max_bytes:
        raise FetchError(f"The video is about {approx / 1024**2:.0f} MB; the upload limit is "
                         f"{max_bytes / 1024**2:.0f} MB.")
    _check_targets(info, resolve)
    state["files"] = max(len(info.get("requested_formats") or []), 1)

    if section:
        ranges = yt_dlp.utils.download_range_func(None, [section])
        ydl.params["download_ranges"] = ranges
    try:
        done = ydl.process_ie_result(info, download=True)
    except Exception as exc:
        if state["abort"] == "cancelled" or isinstance(exc, Cancelled) or cancelled():
            raise Cancelled() from None
        if state["abort"]:
            raise FetchError(state["abort"]) from None
        if isinstance(exc, FetchError):
            raise
        raise _error(exc, quiet) from None
    if cancelled():
        raise Cancelled()

    path = None
    for d in (done or {}).get("requested_downloads") or []:
        p = d.get("filepath") or d.get("filename")
        if p and Path(p).is_file():
            path = Path(p)
    if path is None:
        files = [p for p in dest_dir.glob("media.*") if p.is_file() and p.suffix not in (".part", ".ytdl")]
        path = max(files, key=lambda p: p.stat().st_size) if files else None
    if path is None or path.stat().st_size == 0:
        # yt-dlp skips a file over max_filesize without an error
        raise FetchError("The site didn't send a video file (it may be larger than the "
                         f"{max_bytes / 1024**2:.0f} MB upload limit).")
    ext = path.suffix.lower().lstrip(".")
    return Fetched(path=path, original_name=safe_name(info.get("title"), info.get("id"), ext),
                   source=_source(url, info, version, section))
