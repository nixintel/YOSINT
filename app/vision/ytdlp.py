"""Which yt-dlp to use: the one bundled in the image, or a newer one installed from GitHub into the data volume.

YouTube and Twitch change their sites often and yt-dlp releases fixes within days, faster than anyone rebuilds
images. An admin can install the latest release (cameras/ytdlp_update.py) into

    <data>/vendor/yt-dlp/<version>/yt-dlp     (yt-dlp's official single-file build: a zip Python imports from)
    <data>/vendor/yt-dlp/current              (text: the version to use)

The data volume is shared by web, worker and streams, so one update serves every container and survives
restarts. The newer of bundled and installed wins, so rebuilding with a newer bundled version just works.

load() switches versions inside a running process: it drops the old yt_dlp modules and imports again from the
new path. No Django imports.
"""

from __future__ import annotations

import importlib
import os
import re
import sys
import threading
from importlib import metadata
from pathlib import Path

VERSION_RE = re.compile(r"^\d{4}\.\d{1,2}\.\d{1,2}(?:\.\d+)?$")
_lock = threading.Lock()


def vendor_dir() -> Path:
    return Path(os.environ.get("YOSINT_DATA_DIR", "/data")) / "vendor" / "yt-dlp"


def version_key(v: str | None) -> tuple:
    """'2026.12.12' -> (2026, 12, 12); unknown or malformed sorts first."""
    if not v or not VERSION_RE.match(v):
        return ()
    return tuple(int(p) for p in v.split("."))


def bundled_version() -> str | None:
    try:
        return metadata.version("yt-dlp")
    except metadata.PackageNotFoundError:
        return None


def installed() -> tuple[str, Path] | None:
    """The version installed from GitHub and its file, if any (and intact)."""
    base = vendor_dir()
    try:
        version = (base / "current").read_text().strip()
    except OSError:
        return None
    path = base / version / "yt-dlp"
    if not VERSION_RE.match(version) or not path.is_file():
        return None
    return version, path


def desired() -> tuple[str | None, Path | None]:
    """(version, zip path or None for the bundled package): the newer of the two."""
    bundled = bundled_version()
    inst = installed()
    if inst and version_key(inst[0]) > version_key(bundled):
        return inst[0], inst[1]
    return bundled, None


def desired_version() -> str | None:
    return desired()[0]


def _purge() -> None:
    for name in [n for n in sys.modules if n == "yt_dlp" or n.startswith("yt_dlp.")]:
        del sys.modules[name]
    base = str(vendor_dir())
    sys.path[:] = [p for p in sys.path if not p.startswith(base)]


def load():
    """Import (or re-import) the yt_dlp module for the version that should be in use, and return it."""
    with _lock:
        version, path = desired()
        mod = sys.modules.get("yt_dlp")
        if mod is not None:
            loaded = getattr(getattr(mod, "version", None), "__version__", None)
            from_zip = path is not None and str(path) in (getattr(mod, "__file__", "") or "")
            if loaded == version and (path is None or from_zip):
                return mod
        _purge()
        if path is not None:
            sys.path.insert(0, str(path))
        importlib.invalidate_caches()
        return importlib.import_module("yt_dlp")
