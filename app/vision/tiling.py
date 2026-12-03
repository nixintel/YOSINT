"""Tiled detection for large images (satellite scenes, big panoramas). No Django imports.

A YOLO model sees its input at `imgsz` pixels (1024 for the OBB models). A 10 000 px satellite scene shrunk
to that size loses every car, so we cut it into overlapping tiles at full resolution, detect in each, and
merge. Works with oriented-box (OBB) models and with ordinary box models: every detection is stored as a
4-corner polygon in full-image pixels.

Merging duplicates from overlapping tiles:
  * detections touching a tile's inner edge (an object cut in two) rank below whole ones;
  * a lower-ranked detection of the same class is dropped when it overlaps a kept one by IoU >= iou,
    or when most of it (>= 70 %) lies inside a kept one (the cut-off half of an object);
  * with the whole-image pass on, cut-off pieces that no tile saw whole are dropped: such objects are
    bigger than the tile overlap, and the whole-image pass is what finds them properly.

Rotation passes (optional): the whole tiled analysis is repeated on the image turned 90°, 180° and 270°,
the detections are turned back, and everything is merged as above. The models are not fully rotation-
invariant, so an object the model is unsure about at one angle is often found at another. Each object keeps
its best score from any angle, so a few more false positives get through too; ~4× the time.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Callable

import cv2
import numpy as np

from .device import precision_kwargs

ProgressFn = Callable[[float, str], None]
CancelFn = Callable[[], bool]
EDGE_MARGIN = 0.02  # of the tile size: a box this close to an inner tile edge was probably cut off
CONTAINED = 0.7  # fraction of the smaller polygon inside the larger one that counts as the same object


@dataclass
class TileParams:
    conf: float = 0.25
    iou: float = 0.5
    imgsz: int = 1024
    classes: list[int] | None = None
    tiling: bool = True
    tile_size: int = 1024
    tile_overlap: float = 0.2
    full_image_pass: bool = True
    rotation_passes: bool = False
    max_det: int = 1000


@dataclass
class TileRunInfo:
    tiles: int = 0
    tile_grid: tuple[int, int] = (1, 1)
    raw_detections: int = 0
    merged_away: int = 0
    seconds: float = 0.0
    rotations: int = 1
    found_by_rotation: int = 0  # objects kept only because a turned pass found them
    task: str = ""
    names: dict = field(default_factory=dict)


def _starts(length: int, size: int, stride: int) -> list[int]:
    if length <= size:
        return [0]
    s = list(range(0, length - size + 1, stride))
    if s[-1] != length - size:
        s.append(length - size)  # last tile flush with the edge, so every tile is full size
    return s


def tile_grid(w: int, h: int, size: int, overlap: float) -> list[tuple[int, int, int, int]]:
    """Tiles (x0, y0, x1, y1) covering a w×h image, `overlap` (0-0.9) shared between neighbours."""
    stride = max(1, int(round(size * (1 - overlap))))
    xs, ys = _starts(w, size, stride), _starts(h, size, stride)
    return [(x, y, min(x + size, w), min(y + size, h)) for y in ys for x in xs]


def grid_shape(w: int, h: int, size: int, overlap: float) -> tuple[int, int]:
    stride = max(1, int(round(size * (1 - overlap))))
    return len(_starts(w, size, stride)), len(_starts(h, size, stride))


def _parse(r, names: dict, ox: float, oy: float, scale: float, tile: tuple | None, img_wh: tuple) -> list[dict]:
    """YOLO result -> detections with 4-corner polygons in full-image pixels."""
    out = []
    if getattr(r, "obb", None) is not None and len(r.obb):
        polys = r.obb.xyxyxyxy.cpu().numpy().reshape(-1, 4, 2)
        xywhr = r.obb.xywhr.cpu().numpy()
        cls = r.obb.cls.cpu().numpy().astype(int)
        conf = r.obb.conf.cpu().numpy()
        angles = [math.degrees(float(v[4])) for v in xywhr]
        sizes = [(float(v[2]) * scale, float(v[3]) * scale) for v in xywhr]
    elif getattr(r, "boxes", None) is not None and len(r.boxes):
        b = r.boxes.xyxy.cpu().numpy()
        polys = np.stack([np.stack([b[:, 0], b[:, 1]], 1), np.stack([b[:, 2], b[:, 1]], 1),
                          np.stack([b[:, 2], b[:, 3]], 1), np.stack([b[:, 0], b[:, 3]], 1)], 1)
        cls = r.boxes.cls.cpu().numpy().astype(int)
        conf = r.boxes.conf.cpu().numpy()
        angles = [0.0] * len(cls)
        sizes = [(float(x2 - x1) * scale, float(y2 - y1) * scale) for x1, y1, x2, y2 in b]
    else:
        return out
    W, H = img_wh
    for i in range(len(cls)):
        p = polys[i] * scale + np.array([ox, oy])
        x1, y1 = float(p[:, 0].min()), float(p[:, 1].min())
        x2, y2 = float(p[:, 0].max()), float(p[:, 1].max())
        edge = False
        if tile is not None:
            tx0, ty0, tx1, ty1 = tile
            m = max(3.0, EDGE_MARGIN * max(tx1 - tx0, ty1 - ty0))
            edge = ((tx0 > 0 and x1 - tx0 < m) or (ty0 > 0 and y1 - ty0 < m)
                    or (tx1 < W and tx1 - x2 < m) or (ty1 < H and ty1 - y2 < m))
        w_px, h_px = sizes[i]
        out.append({
            "class_id": int(cls[i]),
            "class_name": str(names.get(int(cls[i]), cls[i])),
            "conf": round(float(conf[i]), 4),
            "polygon": [[round(float(x), 1), round(float(y), 1)] for x, y in p],
            "bbox": [round(max(0.0, x1), 1), round(max(0.0, y1), 1), round(min(float(W), x2), 1),
                     round(min(float(H), y2), 1)],
            "angle": round(angles[i], 2),
            "length_px": round(max(w_px, h_px), 1),
            "width_px": round(min(w_px, h_px), 1),
            "_edge": edge,
        })
    return out


def _area(poly: np.ndarray) -> float:
    return abs(float(cv2.contourArea(poly)))


def merge(dets: list[dict], iou: float, drop_cut: bool = False) -> list[dict]:
    """Greedy, class-aware duplicate removal on polygons (see module docstring)."""
    if not dets:
        return []
    order = sorted(range(len(dets)), key=lambda i: (dets[i]["_edge"], -dets[i]["conf"]))
    polys = [np.asarray(d["polygon"], np.float32) for d in dets]
    areas = [_area(p) for p in polys]
    boxes = np.asarray([d["bbox"] for d in dets], np.float32)
    cls = np.asarray([d["class_id"] for d in dets])
    kept: list[int] = []
    kept_arr = np.zeros(0, int)
    for i in order:
        if kept:
            k = kept_arr
            b = boxes[k]
            hit = ((cls[k] == cls[i]) & (b[:, 0] < boxes[i, 2]) & (b[:, 2] > boxes[i, 0])
                   & (b[:, 1] < boxes[i, 3]) & (b[:, 3] > boxes[i, 1]))
            dup = False
            for j in k[hit]:
                inter, _ = cv2.intersectConvexConvex(polys[i], polys[j])
                if inter <= 0:
                    continue
                union = areas[i] + areas[j] - inter
                smaller = min(areas[i], areas[j]) or 1e-6
                if (union > 0 and inter / union >= iou) or inter / smaller >= CONTAINED:
                    dup = True
                    break
            if dup:
                continue
        if drop_cut and dets[i]["_edge"]:
            continue
        kept.append(i)
        kept_arr = np.asarray(kept)
    out = []
    for i in sorted(kept, key=lambda i: -dets[i]["conf"]):
        d = dict(dets[i])
        d.pop("_edge", None)
        out.append(d)
    return out


def unrotate(d: dict, k: int, W: int, H: int) -> dict:
    """Map a detection found on np.rot90(img, k) back onto the W×H original (in place).

    A 90° turn keeps an oriented box's angle and swaps its sides; length/width are stored as longer/shorter
    side, so only the corners (and the upright bbox) change.
    """
    pts = np.asarray(d["polygon"], np.float64)
    x, y = pts[:, 0], pts[:, 1]
    if k == 1:
        ox, oy = W - y, x
    elif k == 2:
        ox, oy = W - x, H - y
    elif k == 3:
        ox, oy = y, H - x
    else:
        return d
    d["polygon"] = [[round(float(a), 1), round(float(b), 1)] for a, b in zip(ox, oy)]
    d["bbox"] = [round(max(0.0, float(ox.min())), 1), round(max(0.0, float(oy.min())), 1),
                 round(min(float(W), float(ox.max())), 1), round(min(float(H), float(oy.max())), 1)]
    return d


def _clean(d: dict) -> dict:
    return {k: v for k, v in d.items() if not k.startswith("_")}


def _matches(d: dict, others: list[dict], iou: float) -> bool:
    """Does any detection of the same class in `others` cover the same object (upright-box IoU)?"""
    x1, y1, x2, y2 = d["bbox"]
    a = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    for o in others:
        if o["class_id"] != d["class_id"]:
            continue
        ox1, oy1, ox2, oy2 = o["bbox"]
        iw, ih = min(x2, ox2) - max(x1, ox1), min(y2, oy2) - max(y1, oy1)
        if iw <= 0 or ih <= 0:
            continue
        inter = iw * ih
        union = a + max(0.0, ox2 - ox1) * max(0.0, oy2 - oy1) - inter
        if union > 0 and inter / union >= min(iou, 0.3):
            return True
    return False


def detect_tiled(img: np.ndarray, weights: str, p: TileParams, device: str,
                 progress: ProgressFn | None = None, cancelled: CancelFn | None = None,
                 progress_span: tuple[float, float] = (0.0, 1.0)) -> tuple[list[dict], TileRunInfo]:
    """Detect in a BGR image of any size. Returns merged detections (full-image pixels) and run details."""
    from ultralytics import YOLO

    from .detect import Cancelled

    t0 = time.perf_counter()
    model = YOLO(weights)
    names = model.names
    H, W = img.shape[:2]
    kw = dict(conf=p.conf, iou=p.iou, imgsz=p.imgsz, classes=p.classes or None, device=device, verbose=False,
              max_det=p.max_det, **precision_kwargs(device))

    turns = (0, 1, 2, 3) if p.rotation_passes else (0,)
    # the tile layout of each turned image (a 90° turn swaps width and height)
    layouts = []
    for k in turns:
        w, h = (H, W) if k % 2 else (W, H)
        tiles = tile_grid(w, h, p.tile_size, p.tile_overlap) if p.tiling else []
        whole = (not p.tiling) or p.full_image_pass or len(tiles) <= 1
        if len(tiles) <= 1:
            tiles = []  # the image fits in one tile: the whole-image pass covers it
        layouts.append((k, tiles, whole))
    jobs = sum(len(t) + (1 if wh else 0) for _, t, wh in layouts)
    lo, hi = progress_span
    dets: list[dict] = []
    done = 0

    def step(msg):
        if cancelled and cancelled():
            raise Cancelled()
        if progress:
            progress(lo + (hi - lo) * done / max(jobs, 1), msg)

    for k, tiles, whole in layouts:
        view = np.ascontiguousarray(np.rot90(img, k)) if k else img
        vh, vw = view.shape[:2]
        turn = f" (turned {90 * k}°)" if k else ""
        found: list[dict] = []
        if whole:
            step("Detecting on the whole image" + turn)
            # a tile that is not a multiple of imgsz is letterboxed by YOLO; boxes come back in input pixels
            found += _parse(model.predict(view, **kw)[0], names, 0, 0, 1.0, None, (vw, vh))
            done += 1
        for n, t in enumerate(tiles):
            step(f"Tile {n + 1} of {len(tiles)}" + turn)
            x0, y0, x1, y1 = t
            r = model.predict(np.ascontiguousarray(view[y0:y1, x0:x1]), **kw)[0]
            found += _parse(r, names, x0, y0, 1.0, t, (vw, vh))
            done += 1
        for d in found:
            d["_turn"] = k
            if k:
                unrotate(d, k, W, H)
        dets += found

    _, tiles, whole = layouts[0]
    raw = len(dets)
    needs_merge = bool(tiles) or not whole or len(turns) > 1
    drop_cut = any(wh and t for _, t, wh in layouts)
    merged = merge(dets, p.iou, drop_cut=drop_cut) if needs_merge else [_clean(d) for d in dets]
    found_by_rotation = 0
    if len(turns) > 1:
        upright = [d for d in dets if d["_turn"] == 0]
        found_by_rotation = sum(1 for d in merged if d["_turn"] and not _matches(d, upright, p.iou))
    merged = [_clean(d) for d in merged]
    info = TileRunInfo(tiles=len(tiles), tile_grid=grid_shape(W, H, p.tile_size, p.tile_overlap) if tiles else (1, 1),
                       raw_detections=raw, merged_away=raw - len(merged), rotations=len(turns),
                       found_by_rotation=found_by_rotation,
                       seconds=round(time.perf_counter() - t0, 2), task=str(model.task), names=dict(names))
    if progress:
        progress(hi, "Merging detections")
    return merged, info
