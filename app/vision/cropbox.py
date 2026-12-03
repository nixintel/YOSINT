"""Where to cut an object out of an image. Pure Python, shared by the worker (cutting) and the web
container (describing the cut in export manifests)."""

from __future__ import annotations

import re

CROP_PAD = 0.15      # margin around the object, as a fraction of its larger side: keeps some context
CROP_MIN_PAD = 8     # px, so tiny objects still get a little surrounding
CROP_MAX_SIDE = 2048  # long edge of a saved cut-out; bigger objects (harbours) are shrunk to this


def crop_window(bbox, width: int, height: int, pad: float = CROP_PAD, min_pad: int = CROP_MIN_PAD):
    """Pixel window (x0, y0, x1, y1) around an upright box [x1, y1, x2, y2], clipped to the image."""
    x1, y1, x2, y2 = bbox
    m = max(min_pad, pad * max(x2 - x1, y2 - y1))
    return (max(0, int(x1 - m)), max(0, int(y1 - m)), min(int(width), int(round(x2 + m))),
            min(int(height), int(round(y2 + m))))


def crop_rel(det_id: int) -> str:
    """A cut-out's path inside the job's output folder."""
    return f"crops/d{int(det_id)}.jpg"


def safe_name(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(s)).strip("_") or "object"
