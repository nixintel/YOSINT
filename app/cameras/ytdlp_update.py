"""Keep yt-dlp current: check GitHub for its latest release, and install it into the data volume on request.

What is installed is yt-dlp's official single-file build ("yt-dlp", a zip of the Python package) from the
release page, checked against the release's SHA2-256SUMS and test-run before it is switched on. Every
container picks it up through vision/ytdlp.py; running YouTube/Twitch cameras restart onto it (their config
hash includes the version).

Only github.com/yt-dlp/yt-dlp is contacted, and only when cameras are allowed on this server.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import subprocess
import sys
import urllib.request
from datetime import datetime
from urllib.parse import urlsplit

from django.core.cache import cache
from django.utils import timezone

from vision import ytdlp

log = logging.getLogger("cameras.ytdlp")

REPO = "yt-dlp/yt-dlp"
LATEST_API = f"https://api.github.com/repos/{REPO}/releases/latest"
RELEASE_PAGE = f"https://github.com/{REPO}/releases/tag/{{version}}"
DOWNLOAD = f"https://github.com/{REPO}/releases/download/{{version}}/{{name}}"
ASSET = "yt-dlp"            # the platform-independent build: a Python zip app
SUMS = "SHA2-256SUMS"
ALLOWED_HOSTS = {"api.github.com", "github.com", "objects.githubusercontent.com",
                 "release-assets.githubusercontent.com"}  # GitHub redirects downloads to its asset hosts

LATEST_KEY = "yosint:ytdlp:latest"
STREAMS_KEY = "yosint:ytdlp:streams"
LOCK_KEY = "yosint:ytdlp:installing"
CHECK_EVERY_S = 6 * 3600
RETRY_AFTER_ERROR_S = 15 * 60


class UpdateError(Exception):
    pass


def _get(url: str, max_bytes: int, timeout: float = 30.0) -> bytes:
    if urlsplit(url).hostname not in ALLOWED_HOSTS:
        raise UpdateError(f"Refusing to download from {urlsplit(url).hostname}.")
    req = urllib.request.Request(url, headers={"User-Agent": "YOSINT", "Accept": "application/octet-stream, */*"})
    if "api.github.com" in url:
        req.add_header("Accept", "application/vnd.github+json")
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # follows GitHub's redirect to its asset host
        if urlsplit(resp.geturl()).hostname not in ALLOWED_HOSTS:
            raise UpdateError("GitHub redirected the download somewhere unexpected.")
        data = resp.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise UpdateError("The download is far larger than expected.")
    return data


# --- Checking ---------------------------------------------------------------------------------------------

def check_latest(force: bool = False) -> dict:
    """The latest release on GitHub: {"version", "url", "published", "checked_at", "error"}. Cached for 6 h
    (errors for 15 min), so pages never wait on GitHub unless asked to."""
    cached = cache.get(LATEST_KEY)
    if cached and not force:
        return cached
    info = {"version": None, "url": "", "published": "", "checked_at": timezone.now().isoformat(), "error": ""}
    try:
        data = json.loads(_get(LATEST_API, 1_000_000, timeout=15))
        version = str(data.get("tag_name") or "")
        if not ytdlp.VERSION_RE.match(version):
            raise UpdateError(f"GitHub returned an unexpected version name: {version[:40]!r}")
        info.update(version=version, url=RELEASE_PAGE.format(version=version),
                    published=str(data.get("published_at") or ""))
        cache.set(LATEST_KEY, info, CHECK_EVERY_S * 2)
    except Exception as exc:
        info["error"] = f"Couldn't check GitHub: {exc}"[:300]
        prev = cache.get(LATEST_KEY) or {}
        info.update({k: prev[k] for k in ("version", "url", "published") if prev.get(k)})  # keep what we knew
        cache.set(LATEST_KEY, info, RETRY_AFTER_ERROR_S)
    return info


def due_for_check() -> bool:
    info = cache.get(LATEST_KEY)
    return info is None  # expired (6 h after a good check, 15 min after a failed one)


def publish_streams_version() -> None:
    """Called by the streams supervisor: which version its cameras use (it may differ from the web's)."""
    cache.set(STREAMS_KEY, ytdlp.desired_version() or "", 120)


def _when(iso: str | None):
    try:
        return datetime.fromisoformat(iso) if iso else None
    except ValueError:
        return None


def status() -> dict:
    latest = cache.get(LATEST_KEY) or {}
    in_use = ytdlp.desired_version()
    streams = cache.get(STREAMS_KEY)
    inst = ytdlp.installed()
    newest = latest.get("version")
    used = [v for v in (in_use, streams) if v]  # web and streams can differ (images built at different times)
    return {
        "in_use": in_use, "bundled": ytdlp.bundled_version(), "installed": inst[0] if inst else None,
        "streams": streams, "latest": newest, "latest_url": latest.get("url", ""),
        "published": latest.get("published", ""), "checked_at": _when(latest.get("checked_at")),
        "error": latest.get("error", ""), "installing": bool(cache.get(LOCK_KEY)),
        "update_available": bool(newest) and (not used or any(
            ytdlp.version_key(newest) > ytdlp.version_key(v) for v in used)),
    }


# --- Installing -------------------------------------------------------------------------------------------

def _expected_sha(sums: str, name: str) -> str:
    for line in sums.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[1].lstrip("*") == name and len(parts[0]) == 64:
            return parts[0].lower()
    raise UpdateError(f"The release's {SUMS} doesn't list {name}.")


def install(version: str | None = None) -> str:
    """Download, verify, test and switch to a release (default: the latest). Returns the version installed."""
    if not cache.add(LOCK_KEY, 1, 600):
        raise UpdateError("An update is already running.")
    staging = None
    try:
        if version is None:
            info = check_latest(force=True)
            if not info.get("version"):
                raise UpdateError(info.get("error") or "Couldn't find the latest release.")
            version = info["version"]
        if not ytdlp.VERSION_RE.match(version):
            raise UpdateError("Not a yt-dlp version.")

        sums = _get(DOWNLOAD.format(version=version, name=SUMS), 100_000).decode("utf-8", "replace")
        want = _expected_sha(sums, ASSET)
        blob = _get(DOWNLOAD.format(version=version, name=ASSET), 50_000_000, timeout=120)
        got = hashlib.sha256(blob).hexdigest()
        if got != want:
            raise UpdateError("The download doesn't match the release's checksum; nothing was changed.")

        base = ytdlp.vendor_dir()
        base.mkdir(parents=True, exist_ok=True)
        staging = base / f".{version}.{os.getpid()}.tmp"
        shutil.rmtree(staging, ignore_errors=True)
        staging.mkdir()
        (staging / ASSET).write_bytes(blob)

        # it must run and report the version it claims, before anything uses it
        try:
            proc = subprocess.run([sys.executable, str(staging / ASSET), "--version"], capture_output=True,
                                  text=True, timeout=60, env={"PATH": os.environ.get("PATH", ""), "HOME": "/tmp"})
        except subprocess.TimeoutExpired:
            raise UpdateError("The new yt-dlp didn't start in time; nothing was changed.") from None
        if proc.returncode != 0 or proc.stdout.strip() != version:
            raise UpdateError("The new yt-dlp didn't run correctly; nothing was changed. "
                              + (proc.stderr.strip().splitlines() or [""])[-1][:200])

        final = base / version
        shutil.rmtree(final, ignore_errors=True)
        staging.rename(final)
        staging = None
        tmp = base / f".current.{os.getpid()}"
        tmp.write_text(version)
        os.replace(tmp, base / "current")  # atomic: every container sees the old or the new version, never half
        for old in base.iterdir():  # keep only the version in use
            if old.is_dir() and old.name != version and not old.name.startswith("."):
                shutil.rmtree(old, ignore_errors=True)
        ytdlp.load()  # this process switches now; others on their next use
        log.info("yt-dlp %s installed from GitHub", version)
        return version
    finally:
        if staging is not None:
            shutil.rmtree(staging, ignore_errors=True)
        cache.delete(LOCK_KEY)


def periodic_check() -> None:
    """From the streams supervisor loop: check GitHub every 6 h, but only on servers that use cameras."""
    from sitesettings.models import SiteSettings

    if due_for_check() and SiteSettings.load().allow_cameras:
        info = check_latest(force=True)
        if info.get("error"):
            log.warning("%s", info["error"])
        elif ytdlp.version_key(info["version"]) > ytdlp.version_key(ytdlp.desired_version()):
            log.info("yt-dlp %s is available (in use: %s)", info["version"], ytdlp.desired_version())
