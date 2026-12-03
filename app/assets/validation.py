"""Upload validation: only genuinely supported image/video files get in.

Three layers, all of which must pass:
  1. extension is on the (admin-configurable) allow-list
  2. content sniffing agrees with the extension (a renamed .exe is rejected)
  3. the file actually decodes (Pillow for images, ffprobe for video) and is within limits
This module has no Django dependency.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

import filetype
from PIL import ExifTags, Image, UnidentifiedImageError

IMAGE_MIMES = {
    "jpg": {"image/jpeg"},
    "jpeg": {"image/jpeg"},
    "png": {"image/png"},
    "bmp": {"image/bmp", "image/x-ms-bmp"},
    "webp": {"image/webp"},
    "tif": {"image/tiff"},
    "tiff": {"image/tiff"},
}
_ISO_BMFF = {"video/mp4", "video/quicktime", "video/x-m4v", "video/3gpp"}
_MKV = {"video/x-matroska", "video/webm"}
VIDEO_MIMES = {
    "mp4": _ISO_BMFF,
    "mov": _ISO_BMFF,
    "m4v": _ISO_BMFF,
    "avi": {"video/x-msvideo"},
    "mkv": _MKV,
    "webm": _MKV,
}
# ffprobe format_name token expected per extension (used when magic sniffing is inconclusive)
FFPROBE_FORMAT = {"mp4": "mov", "mov": "mov", "m4v": "mov", "avi": "avi", "mkv": "matroska", "webm": "webm"}


class UploadRejected(Exception):
    pass


@dataclass
class Limits:
    image_exts: list[str]
    video_exts: list[str]
    max_bytes: int
    max_video_seconds: float
    max_image_megapixels: int


@dataclass
class ValidatedFile:
    kind: str
    ext: str
    mime: str
    width: int | None = None
    height: int | None = None
    duration_s: float | None = None
    fps: float | None = None
    frame_count: int | None = None
    metadata: dict = field(default_factory=dict)


def _ext(name: str) -> str:
    return Path(name).suffix.lower().lstrip(".")


def validate_file(path: Path, original_name: str, size: int, limits: Limits) -> ValidatedFile:
    ext = _ext(original_name)
    if ext in limits.image_exts:
        kind = "image"
    elif ext in limits.video_exts:
        kind = "video"
    else:
        allowed = ", ".join(sorted(limits.image_exts + limits.video_exts))
        raise UploadRejected(f"'.{ext or '?'}' files are not supported. Allowed: {allowed}.")

    if size == 0:
        raise UploadRejected("The file is empty.")
    if size > limits.max_bytes:
        raise UploadRejected(f"File is {size / 1024**2:.0f} MB; the limit is {limits.max_bytes / 1024**2:.0f} MB.")

    guess = filetype.guess(str(path))
    sniffed = guess.mime if guess else None
    expected = IMAGE_MIMES[ext] if kind == "image" else VIDEO_MIMES[ext]

    if kind == "image":
        if sniffed not in expected:
            raise UploadRejected(f"File content ({sniffed or 'unknown'}) does not match the '.{ext}' extension.")
        return _validate_image(path, ext, sniffed, limits)

    if sniffed is not None and sniffed not in expected:
        raise UploadRejected(f"File content ({sniffed}) does not match the '.{ext}' extension.")
    return _validate_video(path, ext, sniffed, limits, sniffed_ok=sniffed is not None)


def _validate_tiff(path: Path, ext: str, mime: str, limits: Limits) -> ValidatedFile:
    """TIFFs (including 16-bit, multi-band and GeoTIFF) are read with rasterio/GDAL, which handles far more
    of them than Pillow. Georeferencing, if present, is recorded for map coordinates later."""
    from vision import geo

    try:
        ri = geo.raster_info(path)
    except Exception as exc:
        raise UploadRejected(f"TIFF could not be read ({exc.__class__.__name__}). It may be corrupt.")
    if ri["width"] * ri["height"] > limits.max_image_megapixels * 1_000_000:
        raise UploadRejected(f"Image exceeds the {limits.max_image_megapixels} megapixel limit.")
    try:
        geo.read_rgb(path, None, 512)  # decodes (a reduced copy of) the pixels: catches broken files
        info = geo.georef_info(path)
    except Exception as exc:
        raise UploadRejected(f"TIFF could not be decoded ({exc.__class__.__name__}). It may be corrupt.")
    meta = {"format": "TIFF", "raster": ri, "geo": info, "exif": {}}
    try:  # EXIF/TIFF tags via Pillow when it can open the file (not all GeoTIFFs)
        Image.MAX_IMAGE_PIXELS = None
        with Image.open(path) as im:
            meta["exif"] = _exif(im)
    except Exception:
        pass
    finally:
        Image.MAX_IMAGE_PIXELS = limits.max_image_megapixels * 1_000_000
    return ValidatedFile(kind="image", ext=ext, mime=mime, width=ri["width"], height=ri["height"], metadata=meta)


def _validate_image(path: Path, ext: str, mime: str, limits: Limits) -> ValidatedFile:
    if ext in ("tif", "tiff"):
        return _validate_tiff(path, ext, mime, limits)
    Image.MAX_IMAGE_PIXELS = limits.max_image_megapixels * 1_000_000
    try:
        with Image.open(path) as im:
            im.verify()
        with Image.open(path) as im:  # verify() invalidates the object; reopen for metadata
            width, height = im.size
            im.load()  # full decode catches truncated files
            meta = {"format": im.format, "mode": im.mode, "exif": _exif(im)}
    except Image.DecompressionBombError:
        raise UploadRejected(f"Image exceeds the {limits.max_image_megapixels} megapixel limit.")
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise UploadRejected(f"Image could not be decoded ({exc.__class__.__name__}). It may be corrupt.")
    return ValidatedFile(kind="image", ext=ext, mime=mime, width=width, height=height, metadata=meta)


def _exif(im: Image.Image) -> dict:
    out: dict = {}
    try:
        exif = im.getexif()
    except Exception:
        return out
    for tag, value in exif.items():
        out[ExifTags.TAGS.get(tag, str(tag))] = _clean(value)
    try:
        gps = exif.get_ifd(ExifTags.IFD.GPSInfo)
        if gps:
            out["GPSInfo"] = {ExifTags.GPSTAGS.get(k, str(k)): _clean(v) for k, v in gps.items()}
            latlon = _gps_to_decimal(gps)
            if latlon:
                out["gps_decimal"] = latlon
    except Exception:
        pass
    return out


def _clean(v):
    if isinstance(v, bytes):
        return v[:64].hex() + ("…" if len(v) > 64 else "")
    if isinstance(v, (tuple, list)):  # TIFF tags such as StripOffsets can hold thousands of values
        return [_clean(x) for x in v[:32]] + (["…"] if len(v) > 32 else [])
    if isinstance(v, (int, str, bool)) or v is None:
        return v if not isinstance(v, str) else v[:500].replace("\x00", "")
    try:
        return float(v)
    except (TypeError, ValueError):
        return str(v)[:500]


def _gps_to_decimal(gps) -> dict | None:
    def dms(vals, ref):
        d, m, s = (float(x) for x in vals)
        dec = d + m / 60 + s / 3600
        return -dec if ref in ("S", "W") else dec

    try:
        return {"lat": round(dms(gps[2], gps[1]), 7), "lon": round(dms(gps[4], gps[3]), 7)}
    except Exception:
        return None


def _validate_video(path: Path, ext: str, mime: str | None, limits: Limits, sniffed_ok: bool) -> ValidatedFile:
    try:
        proc = subprocess.run(
            ["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(path)],
            capture_output=True, text=True, timeout=60,
        )
    except subprocess.TimeoutExpired:
        raise UploadRejected("Video probing timed out.")
    if proc.returncode != 0:
        raise UploadRejected("Video could not be read. It may be corrupt or use an unsupported codec.")
    info = json.loads(proc.stdout or "{}")
    fmt = info.get("format", {})
    if not sniffed_ok and FFPROBE_FORMAT[ext] not in fmt.get("format_name", "").split(","):
        raise UploadRejected(f"File content does not look like a .{ext} video.")
    vstreams = [s for s in info.get("streams", []) if s.get("codec_type") == "video"
                and not s.get("disposition", {}).get("attached_pic")]
    if not vstreams:
        raise UploadRejected("No video stream found in the file.")
    vs = vstreams[0]
    try:
        duration = float(fmt.get("duration") or vs.get("duration") or 0)
    except ValueError:
        duration = 0
    if duration <= 0:
        raise UploadRejected("Could not determine the video duration.")
    if duration > limits.max_video_seconds:
        raise UploadRejected(
            f"Video is {duration / 60:.1f} min long; the limit is {limits.max_video_seconds / 60:.1f} min. "
            "Trim it first or ask an admin to raise the limit."
        )
    fps = None
    for key in ("avg_frame_rate", "r_frame_rate"):
        try:
            f = Fraction(vs.get(key, "0/0"))
            if f > 0:
                fps = round(float(f), 3)
                break
        except (ZeroDivisionError, ValueError):
            continue
    frames = vs.get("nb_frames")
    frame_count = int(frames) if frames and str(frames).isdigit() else (int(duration * fps) if fps else None)
    meta = {
        "container": fmt.get("format_name"),
        "codec": vs.get("codec_name"),
        "bit_rate": fmt.get("bit_rate"),
        "rotation": (vs.get("tags") or {}).get("rotate"),
        "tags": fmt.get("tags", {}),
        "audio": any(s.get("codec_type") == "audio" for s in info.get("streams", [])),
    }
    return ValidatedFile(
        kind="video", ext=ext, mime=mime or f"video/{ext}",
        width=vs.get("width"), height=vs.get("height"),
        duration_s=round(duration, 3), fps=fps, frame_count=frame_count, metadata=meta,
    )
