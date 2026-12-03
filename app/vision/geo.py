"""Raster reading and georeferencing (GeoTIFF) with rasterio. No cv2, so the web container can use it too.

A GeoTIFF stores an affine transform (pixel -> map coordinates) and a CRS. We keep both as plain JSON
(`georef_info`) so pixel positions can be turned into longitude/latitude later without the file.
"""

from __future__ import annotations

import math
import warnings
from pathlib import Path

import numpy as np

TIFF_EXTS = {"tif", "tiff"}
EARTH_R = 6_371_008.8  # mean Earth radius (m)


def is_tiff(path: Path | str) -> bool:
    return Path(path).suffix.lower().lstrip(".") in TIFF_EXTS


def _open(path):
    import rasterio
    from rasterio.errors import NotGeoreferencedWarning

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NotGeoreferencedWarning)
        return rasterio.open(str(path))


def georef_info(path: Path | str) -> dict | None:
    """CRS, transform, bounds (lon/lat) and ground resolution of a georeferenced raster; None if it isn't one."""
    with _open(path) as ds:
        if ds.crs is None or ds.transform.is_identity:
            return None
        t = ds.transform
        info = {
            "crs": ds.crs.to_string(),
            "epsg": ds.crs.to_epsg(),
            "crs_name": _crs_name(ds.crs),
            "transform": [t.a, t.b, t.c, t.d, t.e, t.f],
            "width": ds.width,
            "height": ds.height,
        }
    lon, lat = pixels_to_lonlat(info, [0, info["width"], info["width"], 0, info["width"] / 2],
                                [0, 0, info["height"], info["height"], info["height"] / 2])
    if not all(math.isfinite(v) for v in list(lon) + list(lat)):
        return None
    info["bounds_lonlat"] = [round(min(lon[:4]), 7), round(min(lat[:4]), 7), round(max(lon[:4]), 7), round(max(lat[:4]), 7)]
    info["centre_lonlat"] = [round(lon[4], 7), round(lat[4], 7)]
    info["gsd_m"] = round(ground_resolution(info), 4)
    return info


def _crs_name(crs) -> str:
    """Human name from the WKT, e.g. 'WGS 84 / UTM zone 30N'."""
    import re

    try:
        m = re.match(r'^\s*\w+\["([^"]+)"', crs.to_wkt())
        return m.group(1) if m else crs.to_string()
    except Exception:
        return crs.to_string()


def pixels_to_lonlat(info: dict, xs, ys) -> tuple[list[float], list[float]]:
    """Pixel (column, row) positions -> (longitudes, latitudes) in WGS84."""
    from rasterio.crs import CRS
    from rasterio.transform import Affine
    from rasterio.warp import transform as warp

    a, b, c, d, e, f = info["transform"]
    t = Affine(a, b, c, d, e, f)
    mx, my = [], []
    for x, y in zip(xs, ys):
        X, Y = t * (float(x), float(y))
        mx.append(X)
        my.append(Y)
    if not mx:
        return [], []
    src = CRS.from_string(info["crs"])
    if src.to_epsg() == 4326:
        return mx, my
    lon, lat = warp(src, CRS.from_epsg(4326), mx, my)
    return list(lon), list(lat)


def haversine_m(lon1, lat1, lon2, lat2) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    h = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * EARTH_R * math.asin(min(1.0, math.sqrt(h)))


def ground_resolution(info: dict) -> float:
    """Metres per pixel at the image centre (average of the x and y directions)."""
    cx, cy = info["width"] / 2, info["height"] / 2
    lon, lat = pixels_to_lonlat(info, [cx, cx + 1, cx], [cy, cy, cy + 1])
    return (haversine_m(lon[0], lat[0], lon[1], lat[1]) + haversine_m(lon[0], lat[0], lon[2], lat[2])) / 2


def raster_info(path: Path | str) -> dict:
    with _open(path) as ds:
        return {"width": ds.width, "height": ds.height, "bands": ds.count, "dtype": ds.dtypes[0],
                "colorinterp": [c.name for c in ds.colorinterp], "driver": ds.driver}


def _to_uint8(arr: np.ndarray) -> np.ndarray:
    """Scale one band to 0-255. 8-bit data is kept; anything else gets a 2-98 percentile stretch."""
    if arr.dtype == np.uint8:
        return arr
    a = arr.astype(np.float32)
    finite = a[np.isfinite(a)]
    sample = finite[:: max(1, finite.size // 2_000_000)] if finite.size else finite
    if sample.size == 0:
        return np.zeros(arr.shape, np.uint8)
    lo, hi = np.percentile(sample, [2, 98])
    if hi <= lo:
        hi = lo + 1
    return np.clip((np.nan_to_num(a, nan=lo) - lo) * (255.0 / (hi - lo)), 0, 255).astype(np.uint8)


def pick_bands(count: int, bands: list[int] | None) -> list[int]:
    """1-based band numbers to show as R, G, B. Falls back to grey (band 1) for single-band rasters."""
    if bands and all(1 <= b <= count for b in bands):
        return bands * 3 if len(bands) == 1 else bands[:3]
    if count >= 3:
        return [1, 2, 3]
    return [1, 1, 1]


def read_rgb(path: Path | str, bands: list[int] | None = None, max_long_edge: int | None = None) -> np.ndarray:
    """The raster as an H×W×3 uint8 RGB array, optionally read at reduced size (fast: uses overviews/decimation)."""
    from rasterio.enums import Resampling

    with _open(path) as ds:
        use = pick_bands(ds.count, bands)
        out_shape = None
        if max_long_edge and max(ds.width, ds.height) > max_long_edge:
            s = max_long_edge / max(ds.width, ds.height)
            out_shape = (len(set(use)), max(1, round(ds.height * s)), max(1, round(ds.width * s)))
        uniq = sorted(set(use))
        data = ds.read(uniq, out_shape=out_shape, resampling=Resampling.average if out_shape else Resampling.nearest)
    by_band = {b: _to_uint8(data[i]) for i, b in enumerate(uniq)}
    return np.dstack([by_band[b] for b in use])


def geojson(dets: list[dict], props: dict | None = None) -> dict:
    """FeatureCollection of detection polygons in WGS84 (lon, lat). Detections without coordinates are skipped."""
    feats = []
    for d in dets:
        ring = d.get("geo_polygon")
        if not ring:
            continue
        feats.append({
            "type": "Feature",
            "geometry": {"type": "Polygon", "coordinates": [ring + [ring[0]]]},
            "properties": {k: d.get(k) for k in ("id", "class_name", "class_id", "conf", "angle", "length_m",
                                                 "width_m", "lon", "lat") if d.get(k) is not None},
        })
    out = {"type": "FeatureCollection", "features": feats}
    if props:
        out["properties"] = props
    return out
