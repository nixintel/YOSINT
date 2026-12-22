"""Motion gating inside the watch zone: only frames with enough movement get sent to YOLO."""

from __future__ import annotations

import cv2
import numpy as np

PROC_MAX_SIDE = 640  # motion is measured on a downscaled copy of the zone, for speed (keyframe jobs)


class MotionDetector:
    """method: 'mog2' (background model; best for fixed cameras) or 'framediff' (difference from the
    previous checked frame; reacts faster, more sensitive to camera shake).

    history: how many checked frames the background model remembers (mog2). After a call, `boxes` holds the
    moving areas at least min_area_px big, as (x1, y1, x2, y2) in full-resolution zone pixels."""

    def __init__(self, method: str = "mog2", min_area_px: int = 500, blur: int = 5, history: int = 300,
                 max_side: int | None = None):
        # max_side: the zone is shrunk to this before measuring. Smaller is faster but erases small movers:
        # at 640 px anything under ~70 full-resolution pixels (a distant bird) is smoothed away.
        self.max_side = int(max_side or PROC_MAX_SIDE)
        self.method = method
        self.min_area_px = max(0, int(min_area_px))
        self.blur = blur if blur % 2 == 1 else blur + 1
        self.prev = None
        self.frames = 0
        self.boxes: list[tuple[int, int, int, int]] = []
        self.sub = cv2.createBackgroundSubtractorMOG2(history=max(2, int(history)), varThreshold=25,
                                                      detectShadows=True) \
            if method == "mog2" else None
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    def __call__(self, roi: np.ndarray) -> tuple[bool, int]:
        """Returns (motion?, largest moving area in full-resolution zone pixels)."""
        h, w = roi.shape[:2]
        scale = min(1.0, self.max_side / max(h, w))
        small = cv2.resize(roi, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA) \
            if scale < 1.0 else roi
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        if self.blur > 1:
            gray = cv2.GaussianBlur(gray, (self.blur, self.blur), 0)
        self.frames += 1
        self.boxes = []
        if self.method == "mog2":
            fg = self.sub.apply(gray)
            _, mask = cv2.threshold(fg, 200, 255, cv2.THRESH_BINARY)  # drop shadows (127)
        else:
            if self.prev is None or self.prev.shape != gray.shape:
                self.prev = gray
                return False, 0
            diff = cv2.absdiff(self.prev, gray)
            self.prev = gray
            _, mask = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)
        if self.frames <= 1:  # the first frame has no background yet: everything looks like motion
            return False, 0
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.kernel)
        mask = cv2.dilate(mask, self.kernel, iterations=2)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        areas = [cv2.contourArea(c) / (scale * scale) for c in contours]
        largest = max(areas, default=0.0)
        for c, a in zip(contours, areas):
            if a >= self.min_area_px:
                x, y, bw, bh = cv2.boundingRect(c)
                self.boxes.append((int(x / scale), int(y / scale), int((x + bw) / scale), int((y + bh) / scale)))
        return largest >= self.min_area_px, int(largest)
