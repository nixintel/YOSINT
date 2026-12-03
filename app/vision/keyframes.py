"""Keyframe extraction from video (Feature 3). No Django imports.

For every Nth frame:
  1. cut out the watch zone (normalised left/top/right/bottom)
  2. if motion gating is on, skip the frame unless something moved in the zone
  3. run YOLO on the zone only (small objects in the zone get more pixels)
  4. map boxes back to full-frame coordinates
  5. save a keyframe if any detected class is out of its cooldown and the frame is not a
     near-duplicate (perceptual hash) of the last saved keyframe
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from .annotate import draw_boxes
from .crops import crop_box
from .detect import Cancelled
from .device import precision_kwargs
from .motion import MotionDetector


@dataclass
class KeyframeParams:
    conf: float = 0.5
    imgsz: int = 640
    zone: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0)  # left, top, right, bottom (0-1)
    use_motion: bool = True
    motion_method: str = "mog2"
    min_motion_area: int = 500
    check_every_n: int = 2
    cooldown_s: float = 3.0
    classes: list[int] | None = None
    max_keyframes: int = 500
    dedupe_hamming: int = 6
    save_annotated: bool = True
    save_crops: bool = False
    crop_padding: float = 0.1


@dataclass
class KeyframeResult:
    keyframes: list[dict] = field(default_factory=list)
    frames_total: int = 0
    frames_checked: int = 0
    frames_with_motion: int = 0
    frames_detected: int = 0
    seconds: float = 0.0
    stopped_at_max: bool = False


def zone_pixels(zone, w: int, h: int) -> tuple[int, int, int, int]:
    l, t, r, b = zone
    x1, y1 = int(round(l * w)), int(round(t * h))
    x2, y2 = int(round(r * w)), int(round(b * h))
    x1, y1 = min(max(x1, 0), w - 1), min(max(y1, 0), h - 1)
    x2, y2 = max(min(x2, w), x1 + 1), max(min(y2, h), y1 + 1)
    return x1, y1, x2, y2


def dhash(img: np.ndarray, size: int = 8) -> int:
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    g = cv2.resize(g, (size + 1, size), interpolation=cv2.INTER_AREA)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


class KeyframeSelector:
    """Decides which frames become keyframes, given the detections in each checked frame.

    Used two ways:
      * fast keyframes (extract_keyframes below): YOLO runs only on the watch zone and only when something moved;
      * combined video analysis (detect.detect_video): the detection pass already finds and tracks every object,
        and hands each analysed frame here, so the video is decoded and analysed once.

    A keyframe is saved when an object is "due". With tracking the key is the track ID, so a second person walking
    in triggers a new keyframe even while the first is still in view; without tracking it is the class name.
      * rearm_when_away=False (fast keyframes): due when no keyframe for it in the last cooldown_s, so a parked
        car is re-captured every cooldown_s.
      * rearm_when_away=True (combined run): due when first seen, or seen again after being out of view for at
        least cooldown_s, so someone standing still in shot gives one keyframe, not one every few seconds.
    Near-identical frames (perceptual hash within dedupe_hamming of the last keyframe) are skipped.
    """

    def __init__(self, params: KeyframeParams, size: tuple[int, int], out_dir: Path, need_crops: bool = False,
                 min_conf: float = 0.0, rearm_when_away: bool = False):
        self.p = params
        self.size = size
        self.zone_px = zone_pixels(params.zone, *size)
        self.min_conf = min_conf
        self.rearm_when_away = rearm_when_away
        self.crops = params.save_crops or need_crops
        self.kf_dir, self.crop_dir = out_dir / "keyframes", out_dir / "crops"
        self.kf_dir.mkdir(parents=True, exist_ok=True)
        if self.crops:
            self.crop_dir.mkdir(parents=True, exist_ok=True)
        self.result = KeyframeResult()
        self.last_seen: dict = {}
        self.last_hash: int | None = None
        self.full = False

    @staticmethod
    def _key(d: dict):
        return ("track", d["track_id"]) if d.get("track_id") is not None else ("class", d["class_name"])

    def _in_zone(self, d: dict) -> bool:
        zx1, zy1, zx2, zy2 = self.zone_px
        cx, cy = (d["bbox"][0] + d["bbox"][2]) / 2, (d["bbox"][1] + d["bbox"][3]) / 2
        return zx1 <= cx < zx2 and zy1 <= cy < zy2

    def feed(self, frame, idx: int, t: float, dets: list[dict], motion_area: int = 0) -> bool:
        """Consider one analysed frame. Returns True once max_keyframes is reached (stop feeding)."""
        if self.full:
            return True
        h, w = frame.shape[:2]
        if self.size != (w, h):  # trust the decoded frame over container metadata (e.g. rotated phone video)
            self.size = (w, h)
            self.zone_px = zone_pixels(self.p.zone, w, h)
        dets = [d for d in dets if d["conf"] >= self.min_conf and self._in_zone(d)]
        if not dets:
            return False
        self.result.frames_detected += 1
        due = [d for d in dets if t - self.last_seen.get(self._key(d), -1e9) >= self.p.cooldown_s]
        if self.rearm_when_away or due:  # restart the cooldown of everything in view
            for d in dets:
                self.last_seen[self._key(d)] = t
        if not due:
            return False
        hsh = dhash(frame)
        if (self.p.dedupe_hamming > 0 and self.last_hash is not None
                and hamming(hsh, self.last_hash) <= self.p.dedupe_hamming):
            return False
        self.last_hash = hsh
        kfs = self.result.keyframes
        kf = _save(frame, dets, len(kfs) + 1, idx, t, motion_area, self.zone_px, self.size, self.p,
                   self.kf_dir, self.crop_dir, self.crops)
        kf["new"] = sorted({d["class_name"] for d in due})
        kfs.append(kf)
        if len(kfs) >= self.p.max_keyframes:
            self.result.stopped_at_max = self.full = True
        return self.full


def extract_keyframes(path: Path, weights: str, params: KeyframeParams, device: str, out_dir: Path,
                      need_crops: bool = False,
                      progress: Callable[[float, str], None] | None = None,
                      cancelled: Callable[[], bool] | None = None) -> KeyframeResult:
    """need_crops: also keep crop images in memory/disk (for similarity grouping) even if save_crops is off."""
    from ultralytics import YOLO

    t0 = time.perf_counter()
    model = YOLO(weights)
    names = model.names
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError("OpenCV could not open the video.")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    zx1, zy1, zx2, zy2 = zone_pixels(params.zone, w, h)
    n = max(1, params.check_every_n)
    motion = MotionDetector(params.motion_method, params.min_motion_area) if params.use_motion else None
    kw = dict(conf=params.conf, imgsz=params.imgsz, classes=params.classes or None, device=device,
              verbose=False, **precision_kwargs(device))

    sel = KeyframeSelector(params, (w, h), out_dir, need_crops)
    res = sel.result
    res.frames_total = total
    idx = 0
    last_report = 0.0
    try:
        while True:
            if idx % n != 0:
                if not cap.grab():
                    break
                idx += 1
                continue
            ok, frame = cap.read()
            if not ok:
                break
            t = idx / fps
            res.frames_checked += 1
            roi = frame[zy1:zy2, zx1:zx2]
            moved, area = (True, 0) if motion is None else motion(roi)
            if moved:
                if motion is not None:
                    res.frames_with_motion += 1
                r = model.predict(roi, **kw)[0]
                if sel.feed(frame, idx, t, _to_frame(r, names, zx1, zy1), area):
                    break  # reached max_keyframes
            idx += 1
            now = time.perf_counter()
            if now - last_report > 1.0:
                last_report = now
                if cancelled and cancelled():
                    raise Cancelled()
                if progress and total:
                    progress(min(idx / total, 0.99), f"Frame {idx:,} of {total:,} · {len(res.keyframes)} keyframes")
    finally:
        cap.release()
    res.frames_total = max(total, idx)
    res.seconds = round(time.perf_counter() - t0, 2)
    return res


def _to_frame(result, names, ox: int, oy: int) -> list[dict]:
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return []
    xyxy = boxes.xyxy.cpu().numpy()
    cls = boxes.cls.cpu().numpy().astype(int)
    conf = boxes.conf.cpu().numpy()
    return [{
        "class_id": int(c), "class_name": str(names.get(int(c), c)), "conf": round(float(p), 4),
        "bbox": [round(float(b[0]) + ox, 1), round(float(b[1]) + oy, 1),
                 round(float(b[2]) + ox, 1), round(float(b[3]) + oy, 1)],
        "track_id": None,
    } for b, c, p in zip(xyxy, cls, conf)]


def _save(frame, dets, number, idx, t, area, zone_px, size, params, kf_dir, crop_dir, crops: bool) -> dict:
    stem = f"kf{number:04d}"
    cv2.imwrite(str(kf_dir / f"{stem}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
    kf = {"number": number, "frame_idx": idx, "t": round(t, 3), "motion_area": area,
          "image": f"keyframes/{stem}.jpg", "annotated": None, "detections": []}
    if params.save_annotated:
        ann = frame.copy()
        zx1, zy1, zx2, zy2 = zone_px
        if (zx1, zy1, zx2, zy2) != (0, 0, size[0], size[1]):
            cv2.rectangle(ann, (zx1, zy1), (zx2 - 1, zy2 - 1), (0, 215, 255), 2, cv2.LINE_AA)
        draw_boxes(ann, dets)
        cv2.imwrite(str(kf_dir / f"{stem}_annotated.jpg"), ann, [cv2.IMWRITE_JPEG_QUALITY, 88])
        kf["annotated"] = f"keyframes/{stem}_annotated.jpg"
    for i, d in enumerate(dets):
        d = dict(d)
        d["crop"] = None
        if crops:
            c = crop_box(frame, d["bbox"], params.crop_padding)
            if c is not None and c.size:
                name = f"{stem}_{i:02d}.jpg"
                cv2.imwrite(str(crop_dir / name), c, [cv2.IMWRITE_JPEG_QUALITY, 90])
                d["crop"] = f"crops/{name}"
        kf["detections"].append(d)
    return kf
