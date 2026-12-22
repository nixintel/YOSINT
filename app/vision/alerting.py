"""When does a run of detections become an alert? Pure logic, no OpenCV, so it can be tested anywhere."""

from __future__ import annotations

import math
from collections import deque


def in_zone(det: dict, zone, size) -> bool:
    """Box centre inside the zone (fractions l, t, r, b of the frame). No zone = whole frame."""
    if not zone:
        return True
    w, h = size
    x1, y1, x2, y2 = det["bbox"]
    cx, cy = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h
    left, top, right, bottom = zone
    return left <= cx <= right and top <= cy <= bottom


class AlertTrigger:
    """Fires when a target class is in the zone in at least `min_hits` of the last `window` analysed frames,
    nothing fired in the last `cooldown_s`, and the frame shows at least one object that hasn't fired before
    (by tracker ID). Objects without an ID always count as new."""

    TRACK_MEMORY_S = 3600

    def __init__(self, classes=None, min_hits: int = 3, window: int = 5, cooldown_s: float = 60.0, zone=None):
        self.classes = set(classes or [])
        self.window = max(1, int(window))
        self.min_hits = min(max(1, int(min_hits)), self.window)
        self.cooldown_s = max(0.0, float(cooldown_s))
        self.zone = tuple(zone) if zone and tuple(zone) != (0, 0, 1, 1) else None
        self.hits: deque[bool] = deque(maxlen=self.window)
        self.last_fire = -math.inf
        self.fired_tracks: dict[int, float] = {}

    def matching(self, dets: list[dict], size) -> list[dict]:
        return [d for d in dets if (not self.classes or d["class_id"] in self.classes) and in_zone(d, self.zone, size)]

    def feed(self, t: float, dets: list[dict], size) -> list[dict] | None:
        found = self.matching(dets, size)
        self.hits.append(bool(found))
        if not found or sum(self.hits) < self.min_hits or t - self.last_fire < self.cooldown_s:
            return None
        if self.fired_tracks:
            self.fired_tracks = {k: v for k, v in self.fired_tracks.items() if t - v < self.TRACK_MEMORY_S}
        new = [d for d in found if d.get("track_id") is None or d["track_id"] not in self.fired_tracks]
        if not new:
            return None
        self.last_fire = t
        for d in found:
            if d.get("track_id") is not None:
                self.fired_tracks[d["track_id"]] = t
        return found


class MotionTrigger:
    """Alerts when something moves in an otherwise still scene: once per burst of movement.

    Fires when movement is seen in at least `min_hits` of the last `window` analysed frames, the trigger is armed
    and nothing fired in the last `cooldown_s`. Firing disarms it; it re-arms once the scene has been still for
    `still_s`. So someone walking through the zone gives one alert, not one every few seconds.

    `confirmed` (from feed) lets a caller also require something else, e.g. that the model recognised one of the
    chosen classes: until it does, the trigger stays armed and waits, within the same burst of movement.
    """

    def __init__(self, min_hits: int = 2, window: int = 3, cooldown_s: float = 0.0, still_s: float = 10.0):
        self.window = max(1, int(window))
        self.min_hits = min(max(1, int(min_hits)), self.window)
        self.cooldown_s = max(0.0, float(cooldown_s))
        self.still_s = max(0.0, float(still_s))
        self.hits: deque[bool] = deque(maxlen=self.window)
        self.armed = True
        self.last_motion = -math.inf
        self.last_fire = -math.inf

    def feed(self, t: float, moving: bool, confirmed: bool = True) -> bool:
        self.hits.append(bool(moving))
        if not moving:
            if not self.armed and t - self.last_motion >= self.still_s:
                self.armed = True
            return False
        self.last_motion = t
        if (not self.armed or not confirmed or sum(self.hits) < self.min_hits
                or t - self.last_fire < self.cooldown_s):
            return False
        self.armed = False
        self.last_fire = t
        return True
