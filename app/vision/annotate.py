"""Drawing helpers. Own implementation so skipped video frames can reuse the last boxes."""

from __future__ import annotations

import cv2
import numpy as np

# Ultralytics-like palette (BGR), indexed by class id.
_PALETTE = [
    (56, 56, 255), (151, 157, 255), (31, 112, 255), (29, 178, 255), (49, 210, 207), (10, 249, 72),
    (23, 204, 146), (134, 219, 61), (52, 147, 26), (187, 212, 0), (168, 153, 44), (255, 194, 0),
    (147, 69, 52), (255, 115, 100), (236, 24, 0), (255, 56, 132), (133, 0, 82), (255, 56, 203),
    (200, 149, 255), (199, 55, 255),
]


def color(class_id: int) -> tuple[int, int, int]:
    return _PALETTE[int(class_id) % len(_PALETTE)]


def draw_boxes(frame: np.ndarray, dets: list[dict], line: int | None = None) -> np.ndarray:
    h, w = frame.shape[:2]
    lw = line or max(1, round((h + w) / 2 * 0.003))
    font_scale = lw / 3
    for d in dets:
        c = color(d["class_id"])
        x1, y1, x2, y2 = (int(round(v)) for v in d["bbox"])
        cv2.rectangle(frame, (x1, y1), (x2, y2), c, lw, cv2.LINE_AA)
        label = f'{d["class_name"]} {d["conf"]:.2f}'
        if d.get("track_id") is not None:
            label = f'#{d["track_id"]} {label}'
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, max(lw - 1, 1))
        top = y1 - th - 6
        if top < 0:  # no room above the box: put the label just inside it
            top = y1
        cv2.rectangle(frame, (x1, top), (x1 + tw + 4, top + th + 6), c, -1)
        cv2.putText(frame, label, (x1 + 2, top + th + 2), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255),
                    max(lw - 1, 1), cv2.LINE_AA)
    return frame
