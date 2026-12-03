"""Satellite / large-image analysis: read (GeoTIFF-aware), tiled detection, map coordinates, outputs.
No Django imports.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from . import geo
from .annotate import color
from .tiling import TileParams, TileRunInfo, detect_tiled

VIEW_MAX = 8192        # long edge of the clean image shown in the browser viewer
ANNOTATED_MAX = 16384  # long edge of the downloadable annotated image
JPEG_MAX = 65500


@dataclass
class SatelliteParams(TileParams):
    bands: list[int] | None = None   # 1-based raster bands shown as R, G, B (GeoTIFF only)
    gsd_m: float = 0.0               # metres per pixel when the file has no georeferencing (0 = unknown)


@dataclass
class SatelliteResult:
    detections: list[dict] = field(default_factory=list)
    width: int = 0
    height: int = 0
    geo: dict | None = None
    gsd_m: float | None = None
    gsd_source: str = ""              # "geotiff", "user" or ""
    tiles: TileRunInfo | None = None
    view_scale: float = 1.0
    annotated_scale: float = 1.0
    outputs: dict = field(default_factory=dict)
    seconds: float = 0.0
    warnings: list[str] = field(default_factory=list)
    image: np.ndarray | None = None   # the analysed picture (BGR), kept so the caller can cut objects out


def load_image(path: Path, bands: list[int] | None = None) -> np.ndarray:
    """BGR uint8 image. TIFFs go through rasterio (16-bit, multi-band and GeoTIFFs); the rest through OpenCV."""
    if geo.is_tiff(path):
        return cv2.cvtColor(geo.read_rgb(path, bands), cv2.COLOR_RGB2BGR)
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("OpenCV could not read the image.")
    return img


def _fit(img: np.ndarray, long_edge: int) -> tuple[np.ndarray, float]:
    h, w = img.shape[:2]
    s = min(1.0, long_edge / max(h, w))
    if s >= 1.0:
        return img, 1.0
    return cv2.resize(img, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA), s


def draw_polygons(img: np.ndarray, dets: list[dict], scale: float = 1.0) -> np.ndarray:
    """Outline each detection; labels only when there are few enough to read."""
    h, w = img.shape[:2]
    lw = max(1, round(max(h, w) / 1800))
    labels = len(dets) <= 400
    fs = max(0.4, lw / 2.5)
    for d in dets:
        c = color(d["class_id"])
        pts = (np.asarray(d["polygon"], np.float32) * scale).round().astype(np.int32)
        cv2.polylines(img, [pts], True, c, lw, cv2.LINE_AA)
        if labels:
            label = f'{d["class_name"]} {d["conf"]:.2f}'
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
            x, y = int(pts[:, 0].min()), int(pts[:, 1].min()) - 3
            y = max(th + 2, y)
            cv2.rectangle(img, (x, y - th - 3), (x + tw + 3, y + 2), c, -1)
            cv2.putText(img, label, (x + 1, y - 1), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def add_geo(dets: list[dict], info: dict | None, gsd_m: float | None):
    """Longitude/latitude (GeoTIFF) and real-world size (GeoTIFF or a user-supplied ground resolution)."""
    if info:
        xs, ys = [], []
        for d in dets:
            pts = d["polygon"]
            xs += [p[0] for p in pts] + [sum(p[0] for p in pts) / 4]
            ys += [p[1] for p in pts] + [sum(p[1] for p in pts) / 4]
        lon, lat = geo.pixels_to_lonlat(info, xs, ys)
        for i, d in enumerate(dets):
            o = i * 5
            ring = [[round(lon[o + k], 7), round(lat[o + k], 7)] for k in range(4)]
            d["geo_polygon"] = ring
            d["lon"], d["lat"] = round(lon[o + 4], 7), round(lat[o + 4], 7)
            sides = [geo.haversine_m(*ring[k], *ring[(k + 1) % 4]) for k in range(4)]
            a, b = (sides[0] + sides[2]) / 2, (sides[1] + sides[3]) / 2
            d["length_m"], d["width_m"] = round(max(a, b), 2), round(min(a, b), 2)
    elif gsd_m:
        for d in dets:
            d["length_m"] = round(d["length_px"] * gsd_m, 2)
            d["width_m"] = round(d["width_px"] * gsd_m, 2)


def analyse(path: Path, weights: str, p: SatelliteParams, device: str, out_dir: Path,
            progress=None, cancelled=None) -> SatelliteResult:
    t0 = time.perf_counter()
    res = SatelliteResult()
    out_dir.mkdir(parents=True, exist_ok=True)
    if progress:
        progress(0.0, "Reading the image")
    info = geo.georef_info(path) if geo.is_tiff(path) else None
    img = load_image(path, p.bands)
    res.height, res.width = img.shape[:2]
    res.geo = info
    if info:
        res.gsd_m, res.gsd_source = info["gsd_m"], "geotiff"
        if p.gsd_m:
            res.warnings.append("The file is georeferenced, so its own ground resolution was used instead of "
                                f"the {p.gsd_m:g} m/pixel you entered.")
    elif p.gsd_m:
        res.gsd_m, res.gsd_source = p.gsd_m, "user"

    dets, tinfo = detect_tiled(img, weights, p, device, progress, cancelled, progress_span=(0.05, 0.9))
    res.tiles = tinfo
    if tinfo.task not in ("obb",):
        res.warnings.append("This model draws upright boxes, not rotated ones, so sizes are of the box, "
                            "not the object. Use an OBB model for satellite imagery.")
    if p.tiling and not tinfo.tiles:
        res.warnings.append("The image fits in a single tile, so it was analysed in one pass.")
    if res.gsd_m and res.gsd_m > 5:
        res.warnings.append(f"Ground resolution is coarse ({res.gsd_m:.1f} m/pixel): cars and small objects "
                            "will not be visible. The bundled model was trained on 0.1–4.5 m/pixel imagery.")

    if progress:
        progress(0.92, "Working out positions and sizes")
    add_geo(dets, info, res.gsd_m)
    res.detections = dets

    if progress:
        progress(0.95, "Saving images")
    view, res.view_scale = _fit(img, VIEW_MAX)
    cv2.imwrite(str(out_dir / "view.jpg"), view, [cv2.IMWRITE_JPEG_QUALITY, 88])
    res.outputs["view"] = "view.jpg"
    ann, res.annotated_scale = _fit(img, min(ANNOTATED_MAX, JPEG_MAX))
    if ann is img:
        ann = img.copy()
    draw_polygons(ann, dets, res.annotated_scale)
    cv2.imwrite(str(out_dir / "annotated.jpg"), ann, [cv2.IMWRITE_JPEG_QUALITY, 90])
    res.outputs["annotated"] = "annotated.jpg"
    res.image = img
    res.seconds = round(time.perf_counter() - t0, 2)
    if progress:
        progress(1.0, "Done")
    return res


def save_crops(img: np.ndarray, items: list[tuple[int, list[float]]], out_dir: Path) -> int:
    """Cut each object out of the full-resolution image: items are (detection id, upright bbox).
    Saved as crops/d<id>.jpg with some margin for context. Returns how many were written."""
    from .cropbox import CROP_MAX_SIDE, crop_rel, crop_window

    h, w = img.shape[:2]
    (out_dir / "crops").mkdir(parents=True, exist_ok=True)
    n = 0
    for det_id, bbox in items:
        x0, y0, x1, y1 = crop_window(bbox, w, h)
        if x1 - x0 < 2 or y1 - y0 < 2:
            continue
        crop, _ = _fit(img[y0:y1, x0:x1], CROP_MAX_SIDE)
        cv2.imwrite(str(out_dir / crop_rel(det_id)), crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
        n += 1
    return n
