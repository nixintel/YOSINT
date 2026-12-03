"""Cut small thumbnails of detected objects out of a video (worker only: needs OpenCV)."""

from __future__ import annotations

from pathlib import Path

import cv2


def crop_box(frame, bbox, pad: float = 0.1):
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = bbox
    px, py = (x2 - x1) * pad, (y2 - y1) * pad
    x1, y1 = max(0, int(x1 - px)), max(0, int(y1 - py))
    x2, y2 = min(w, int(x2 + px)), min(h, int(y2 + py))
    if x2 <= x1 or y2 <= y1:
        return None
    return frame[y1:y2, x1:x2]


def save_thumb(img, path: Path, max_side: int = 160) -> None:
    h, w = img.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    if scale < 1.0:
        img = cv2.resize(img, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, 85])


def extract_video_thumbs(video: Path, wanted: dict[str, dict], out_dir: Path, max_side: int = 160) -> dict[str, str]:
    """wanted: {key: detection dict with frame_idx + bbox}. One sequential pass over the video;
    frames that are not needed are only grabbed, not decoded. Returns {key: relative path}."""
    if not wanted:
        return {}
    by_frame: dict[int, list[tuple[str, list[float]]]] = {}
    for key, d in wanted.items():
        by_frame.setdefault(int(d["frame_idx"]), []).append((key, d["bbox"]))
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: dict[str, str] = {}
    cap = cv2.VideoCapture(str(video))
    last = max(by_frame)
    idx = 0
    try:
        while idx <= last:
            if idx in by_frame:
                ok, frame = cap.read()
                if not ok:
                    break
                for key, bbox in by_frame[idx]:
                    crop = crop_box(frame, bbox)
                    if crop is not None:
                        save_thumb(crop, out_dir / f"{key}.jpg", max_side)
                        saved[key] = f"{out_dir.name}/{key}.jpg"
            elif not cap.grab():
                break
            idx += 1
    finally:
        cap.release()
    return saved
