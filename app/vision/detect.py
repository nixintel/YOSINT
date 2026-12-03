"""Object detection on an image or a video (Feature 1). No Django imports."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import cv2

from .annotate import draw_boxes
from .device import precision_kwargs
from .video_io import transcode_h264

ProgressFn = Callable[[float, str], None]
CancelFn = Callable[[], bool]


class Cancelled(Exception):
    pass


@dataclass
class DetectParams:
    conf: float = 0.25
    imgsz: int = 640
    classes: list[int] | None = None
    vid_stride: int = 1
    track: bool = True
    tracker: str = "bytetrack"
    save_annotated: bool = True


@dataclass
class DetectResult:
    detections: list[dict] = field(default_factory=list)
    outputs: dict = field(default_factory=dict)
    frames_total: int = 0
    frames_processed: int = 0
    seconds: float = 0.0
    fps_processed: float = 0.0


def _parse(result, names: dict, frame_idx: int, t_s: float | None, tracked: bool) -> list[dict]:
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return []
    xyxy = boxes.xyxy.cpu().numpy()
    cls = boxes.cls.cpu().numpy().astype(int)
    conf = boxes.conf.cpu().numpy()
    ids = boxes.id.cpu().numpy().astype(int) if (tracked and boxes.id is not None) else None
    out = []
    for i in range(len(cls)):
        out.append({
            "frame_idx": frame_idx,
            "t_s": t_s,
            "class_id": int(cls[i]),
            "class_name": str(names.get(int(cls[i]), cls[i])),
            "conf": round(float(conf[i]), 4),
            "bbox": [round(float(v), 1) for v in xyxy[i]],
            "track_id": int(ids[i]) if ids is not None else None,
        })
    return out


def detect_image(path: Path, weights: str, params: DetectParams, device: str, out_dir: Path,
                 progress: ProgressFn | None = None) -> DetectResult:
    from ultralytics import YOLO

    t0 = time.perf_counter()
    model = YOLO(weights)
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("OpenCV could not read the image.")
    r = model.predict(img, conf=params.conf, imgsz=params.imgsz, classes=params.classes or None,
                      device=device, verbose=False, **precision_kwargs(device))[0]
    dets = _parse(r, model.names, 0, None, tracked=False)
    res = DetectResult(detections=dets, frames_total=1, frames_processed=1)
    if params.save_annotated:
        out_dir.mkdir(parents=True, exist_ok=True)
        out = out_dir / "annotated.jpg"
        cv2.imwrite(str(out), draw_boxes(img.copy(), dets), [cv2.IMWRITE_JPEG_QUALITY, 90])
        res.outputs["annotated"] = out.name
    res.seconds = round(time.perf_counter() - t0, 2)
    if progress:
        progress(1.0, "Done")
    return res


def detect_video(path: Path, weights: str, params: DetectParams, device: str, out_dir: Path,
                 progress: ProgressFn | None = None, cancelled: CancelFn | None = None,
                 on_frame: Callable[[object, int, float, list[dict]], object] | None = None,
                 status: Callable[[], str] | None = None) -> DetectResult:
    """on_frame(frame, idx, t, detections) is called for every analysed frame, before boxes are drawn on it
    (the combined run picks keyframes this way); status() adds to the progress message."""
    from ultralytics import YOLO

    t0 = time.perf_counter()
    model = YOLO(weights)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError("OpenCV could not open the video.")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    stride = max(1, int(params.vid_stride))

    writer = None
    tmp_video = out_dir / "annotated.tmp.mp4"
    if params.save_annotated:
        out_dir.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(tmp_video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

    kw = dict(conf=params.conf, imgsz=params.imgsz, classes=params.classes or None, device=device,
              verbose=False, **precision_kwargs(device))
    res = DetectResult(frames_total=total)
    last: list[dict] = []
    idx = 0
    last_report = 0.0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % stride == 0:
                if params.track:
                    r = model.track(frame, persist=True, tracker=f"{params.tracker}.yaml", **kw)[0]
                else:
                    r = model.predict(frame, **kw)[0]
                last = _parse(r, model.names, idx, round(idx / fps, 3), tracked=params.track)
                if on_frame is not None:
                    on_frame(frame, idx, idx / fps, last)
                res.detections.extend(last)
                res.frames_processed += 1
            if writer is not None:
                writer.write(draw_boxes(frame, last))
            idx += 1
            now = time.perf_counter()
            if now - last_report > 1.0:
                last_report = now
                if cancelled and cancelled():
                    raise Cancelled()
                if progress and total:
                    progress(min(idx / total, 0.99), f"Frame {idx:,} of {total:,}" + (status() if status else ""))
    finally:
        cap.release()
        if writer is not None:
            writer.release()
    res.frames_total = idx
    if writer is not None:
        if progress:
            progress(0.99, "Encoding annotated video")
        transcode_h264(tmp_video, out_dir / "annotated.mp4")
        res.outputs["annotated"] = "annotated.mp4"
    res.seconds = round(time.perf_counter() - t0, 2)
    res.fps_processed = round(res.frames_processed / res.seconds, 1) if res.seconds else 0.0
    if progress:
        progress(1.0, "Done")
    return res


def summarise(dets: list[dict], tracked: bool) -> dict:
    """Per-class counts. With tracking, 'objects' counts unique track IDs (a better estimate of distinct things)."""
    per: dict[str, dict] = {}
    for d in dets:
        s = per.setdefault(d["class_name"], {"class_id": d["class_id"], "detections": 0, "max_conf": 0.0,
                                             "tracks": set(), "first_t": d["t_s"], "last_t": d["t_s"]})
        s["detections"] += 1
        s["max_conf"] = max(s["max_conf"], d["conf"])
        if d.get("track_id") is not None:
            s["tracks"].add(d["track_id"])
        if d["t_s"] is not None:
            s["first_t"] = min(s["first_t"], d["t_s"])
            s["last_t"] = max(s["last_t"], d["t_s"])
    rows = []
    for name, s in per.items():
        rows.append({"class_name": name, "class_id": s["class_id"], "detections": s["detections"],
                     "objects": len(s["tracks"]) if tracked and s["tracks"] else None,
                     "max_conf": round(s["max_conf"], 3), "first_t": s["first_t"], "last_t": s["last_t"]})
    return {"classes": sorted(rows, key=lambda r: -r["detections"]), "total_detections": len(dets)}
