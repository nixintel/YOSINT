import io
import subprocess
import tempfile
from pathlib import Path

from django.core.files.uploadedfile import SimpleUploadedFile
from PIL import Image


def jpeg_bytes(w=64, h=48, color=(200, 30, 30)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), color).save(buf, "JPEG")
    return buf.getvalue()


def png_bytes(w=32, h=32) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), (0, 120, 255)).save(buf, "PNG")
    return buf.getvalue()


def mp4_bytes(seconds=2, size="160x120", rate=10) -> bytes:
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "t.mp4"
        subprocess.run(
            ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"testsrc=duration={seconds}:size={size}:rate={rate}",
             "-pix_fmt", "yuv420p", str(out)],
            check=True,
        )
        return out.read_bytes()


def upload(name: str, data: bytes, content_type="application/octet-stream") -> SimpleUploadedFile:
    return SimpleUploadedFile(name, data, content_type=content_type)


def geotiff_bytes(w=600, h=400, crs="EPSG:32630", origin=(600000.0, 5640000.0), res=0.5, bands=3,
                  dtype="uint8", georef=True) -> bytes:
    """A small (Geo)TIFF with a gradient and a few bright rectangles, written by rasterio."""
    import numpy as np
    import rasterio
    from rasterio.transform import from_origin

    yy, xx = np.mgrid[0:h, 0:w]
    base = ((xx * 255 / max(w - 1, 1)) * 0.5 + (yy * 255 / max(h - 1, 1)) * 0.3).astype(np.float32)
    base[50:90, 100:200] = 250
    base[200:230, 300:420] = 240
    scale = 255 if dtype == "uint16" else 1
    data = np.stack([(base * (0.8 + 0.1 * b)).clip(0, 255) * scale for b in range(bands)]).astype(dtype)
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "t.tif"
        kw = dict(crs=crs, transform=from_origin(origin[0], origin[1], res, res)) if georef else {}
        with rasterio.open(out, "w", driver="GTiff", width=w, height=h, count=bands, dtype=dtype, **kw) as ds:
            ds.write(data)
        return out.read_bytes()
