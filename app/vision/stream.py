"""Live stream analysis: read frames, run YOLO a few times a second, raise alerts with a snapshot and a clip.

No Django imports (the streams service glues this to the database in cameras/worker.py).

  FrameReader   thread: keeps only the newest frame (so a slow model never falls behind live) and a rolling
                buffer of recent JPEG frames, for the clip's lead-in. Reconnects with backoff.
  AlertTrigger  (vision/alerting.py) debounce, zone, cooldown, once per track.
  ClipRecorder  thread: after an alert, waits post_s seconds, then writes the buffered pre_s + post_s as MP4.
  run_camera    the main loop.
"""

from __future__ import annotations

import logging
import math
import os
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from .alerting import AlertTrigger, MotionTrigger
from .annotate import draw_boxes
from .sources import OFFLINE_RETRY_S, Source, SourceOffline

log = logging.getLogger(__name__)

CONNECTING, LIVE, ERROR, OFFLINE = "connecting", "live", "error", "offline"


# --- Reading -----------------------------------------------------------------------------------------------

class FrameReader(threading.Thread):
    def __init__(self, source: Source, buffer_s: float = 15.0, buffer_fps: float = 10.0, buffer_max_side: int = 1280,
                 max_backoff_s: float = 60.0):
        super().__init__(daemon=True, name="frame-reader")
        self.source = source
        self.buffer_fps = max(1.0, float(buffer_fps))
        self.buffer_max_side = int(buffer_max_side)
        self.max_backoff_s = max_backoff_s
        self.buffer: deque[tuple[float, bytes]] = deque(maxlen=max(2, int(math.ceil(buffer_s * self.buffer_fps))))
        self.state, self.error = CONNECTING, ""
        self.fps_in = 0.0
        self.size: tuple[int, int] | None = None
        self._halt = threading.Event()
        self._cond = threading.Condition()
        self._latest: tuple[int, float, np.ndarray] | None = None
        self._seq = 0
        self._buf_lock = threading.Lock()

    def stop(self):
        self._halt.set()
        with self._cond:
            self._cond.notify_all()

    @property
    def stopped(self) -> bool:
        return self._halt.is_set()

    def wait_frame(self, after_seq: int, timeout: float = 1.0):
        """The newest frame if it is newer than after_seq: (seq, t, frame), else None after timeout."""
        with self._cond:
            if not (self._latest and self._latest[0] > after_seq):
                self._cond.wait(timeout)
            if self._latest and self._latest[0] > after_seq:
                return self._latest
        return None

    def frames_between(self, t0: float, t1: float) -> list[tuple[float, bytes]]:
        with self._buf_lock:
            return [(t, j) for t, j in self.buffer if t0 <= t <= t1]

    def _publish(self, frame: np.ndarray, now: float, last_buf: float) -> float:
        with self._cond:
            self._seq += 1
            self._latest = (self._seq, now, frame)
            self._cond.notify_all()
        if now - last_buf < 1.0 / self.buffer_fps:
            return last_buf
        h, w = frame.shape[:2]
        scale = min(1.0, self.buffer_max_side / max(h, w))
        small = cv2.resize(frame, (int(w * scale) // 2 * 2, int(h * scale) // 2 * 2), interpolation=cv2.INTER_AREA) \
            if scale < 1.0 else frame
        ok, jpg = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ok:
            with self._buf_lock:
                self.buffer.append((now, jpg.tobytes()))
        return now

    def run(self):
        backoff = 1.0
        while not self._halt.is_set():
            self.state = CONNECTING
            try:
                self.source.refresh()
                cap = self.source.open()
            except SourceOffline as exc:  # a channel that isn't live, or a site rate-limiting us: just wait
                self.state, self.error = getattr(exc, "state", OFFLINE), str(exc)
                self._halt.wait(getattr(exc, "retry_s", OFFLINE_RETRY_S))
                backoff = 1.0
                continue
            except Exception as exc:  # a Source that can't even build a capture (bad config, resolver error)
                log.warning("Opening the source failed: %s", exc.__class__.__name__)
                cap = None
                self.error = str(exc)[:500] or "Could not open the stream."
            if cap is None or not cap.isOpened():
                if cap is not None:
                    cap.release()
                    self.error = self.source.diagnose() or "Could not open the stream."
                self.state = ERROR
                self._halt.wait(backoff)
                backoff = min(self.max_backoff_s, backoff * 2)
                continue
            fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
            fps = fps if 1 <= fps <= 120 else 25.0
            got_any, fails, last_buf, count, t_rate = False, 0, 0.0, 0, time.time()
            next_due = time.time()
            while not self._halt.is_set():
                ok, frame = cap.read()
                if not ok or frame is None:
                    fails += 1
                    if fails >= 3:
                        break
                    continue
                fails = 0
                now = time.time()
                if not got_any:
                    got_any, backoff = True, 1.0
                    self.state, self.error = LIVE, ""
                    self.size = (frame.shape[1], frame.shape[0])
                last_buf = self._publish(frame, now, last_buf)
                count += 1
                if now - t_rate >= 5.0:
                    self.fps_in, count, t_rate = round(count / (now - t_rate), 1), 0, now
                if self.source.paced:  # a file or HLS chunks: play them in real time
                    next_due += 1.0 / fps
                    delay = next_due - time.time()
                    if delay > 0:
                        self._halt.wait(delay)
                    else:
                        next_due = time.time()
            cap.release()
            if self._halt.is_set():
                break
            if got_any:  # it was working: the stream ended or stalled. Reconnect straight away.
                self.state, self.error = CONNECTING, "The stream stopped sending frames; reconnecting."
                self._halt.wait(1.0)
            else:
                self.state = ERROR
                self.error = self.source.diagnose() or "Connected, but no frames could be decoded."
                self._halt.wait(backoff)
                backoff = min(self.max_backoff_s, backoff * 2)
        self.state = CONNECTING


# --- Clips -------------------------------------------------------------------------------------------------

class ClipRecorder(threading.Thread):
    """Waits until post_s after the alert, then writes the buffered frames from t0 - pre_s to t0 + post_s."""

    def __init__(self, reader: FrameReader, t0: float, pre_s: float, post_s: float, out_path: Path, key=None):
        super().__init__(daemon=True, name="clip-recorder")
        self.reader, self.t0, self.pre_s, self.post_s = reader, t0, pre_s, post_s
        self.out_path = Path(out_path)
        self.key = key
        self.ok, self.error = False, ""
        self._cancel = threading.Event()

    def finish_now(self):
        """Stop waiting and write what has been buffered so far (used on shutdown)."""
        self._cancel.set()

    def run(self):
        from .video_io import transcode_h264

        self._cancel.wait(max(0.0, self.t0 + self.post_s - time.time()))
        frames = self.reader.frames_between(self.t0 - self.pre_s, self.t0 + self.post_s)
        if len(frames) < 2:
            self.error = "Not enough frames were buffered for a clip."
            return
        tmp = self.out_path.with_suffix(".tmp.mp4")
        try:
            first = cv2.imdecode(np.frombuffer(frames[0][1], np.uint8), cv2.IMREAD_COLOR)
            h, w = first.shape[:2]
            span = frames[-1][0] - frames[0][0]
            fps = min(30.0, max(1.0, (len(frames) - 1) / span)) if span > 0 else 10.0
            self.out_path.parent.mkdir(parents=True, exist_ok=True)
            writer = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            try:
                for _, jpg in frames:
                    img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
                    if img is not None and img.shape[:2] == (h, w):
                        writer.write(img)
            finally:
                writer.release()
            transcode_h264(tmp, self.out_path)
            self.ok = True
        except Exception as exc:
            log.exception("Writing a clip failed")
            self.error = f"{exc.__class__.__name__}: {exc}"[:500]
            tmp.unlink(missing_ok=True)


# --- Main loop ---------------------------------------------------------------------------------------------

@dataclass
class CameraConfig:
    weights: str
    out_dir: Path
    classes: list[int] = field(default_factory=list)
    conf: float = 0.4
    imgsz: int = 640
    sample_fps: float = 2.0
    zone: tuple | None = None
    min_hits: int = 3
    window: int = 5
    cooldown_s: float = 60.0
    pre_s: float = 5.0
    post_s: float = 5.0
    tracker: str = "bytetrack"
    # trigger="motion": alert on movement in the zone; the model (optional) only labels it, or with
    # motion_require_object, must also see one of `classes`
    trigger: str = "objects"
    motion_method: str = "mog2"
    motion_area_pct: float = 0.5   # smallest moving area that counts, % of the zone
    motion_still_s: float = 10.0   # re-arm after the scene has been still this long
    motion_require_object: bool = False
    buffer_fps: float = 10.0
    preview_every_s: float = 1.0
    status_every_s: float = 5.0


MOTION = "motion"
SCENE_CHANGE_FRAC = 0.5  # more than this much of the zone changing at once = camera cut / lighting, not movement
MOTION_WARMUP = 4        # analysed frames before a (re)started background model is trusted
MOTION_COLOR = (0, 165, 255)  # orange (BGR)
MOTION_MAX_SIDE = 1280   # cameras measure movement at up to 1280 px: small, distant things matter here
PEAK_WINDOW_S = 60.0     # "largest movement in the last minute", shown on the camera page to help tuning


def draw_motion(img: np.ndarray, dets: list[dict]) -> np.ndarray:
    """Moving areas: a thin orange outline, labelled 'motion'. Model detections are drawn by draw_boxes."""
    h, w = img.shape[:2]
    lw = max(1, round((h + w) / 2 * 0.002))
    for d in dets:
        x1, y1, x2, y2 = (int(round(v)) for v in d["bbox"])
        cv2.rectangle(img, (x1, y1), (x2, y2), MOTION_COLOR, lw, cv2.LINE_AA)
        cv2.putText(img, MOTION, (x1 + 2, max(y1 - 4, 12)), cv2.FONT_HERSHEY_SIMPLEX, lw / 3, MOTION_COLOR,
                    max(lw - 1, 1), cv2.LINE_AA)
    return img


def annotate(frame: np.ndarray, dets: list[dict], zone) -> np.ndarray:
    moving = [d for d in dets if d["class_name"] == MOTION and d.get("class_id", 0) < 0]
    objects = [d for d in dets if d not in moving]
    return draw_zone(draw_boxes(draw_motion(frame.copy(), moving), objects), zone)


class MotionWatch:
    """Movement in the zone, for trigger="motion": wraps MotionDetector with a size threshold relative to the
    zone, a warm-up, and a reset on scene changes (a YouTube stream cutting to another camera, lights on)."""

    def __init__(self, cfg: "CameraConfig"):
        self.cfg = cfg
        self.detector = None
        self.size = None
        self.frames = 0
        self.peaks: deque[tuple[float, float]] = deque()  # (time, largest moving area as % of the zone)

    def _reset(self, size):
        from .keyframes import zone_pixels
        from .motion import MotionDetector

        w, h = size
        self.px = zone_pixels(self.cfg.zone or (0.0, 0.0, 1.0, 1.0), w, h)
        x1, y1, x2, y2 = self.px
        self.zone_area = max(1, (x2 - x1) * (y2 - y1))
        min_area = max(16, int(self.zone_area * self.cfg.motion_area_pct / 100))
        # remember ~30 s of background, whatever the analysis rate: slow changes (clouds, dusk) fade into it
        history = max(10, int(30 * self.cfg.sample_fps))
        self.detector = MotionDetector(self.cfg.motion_method, min_area_px=min_area, history=history,
                                       max_side=MOTION_MAX_SIDE)
        self.size, self.frames = size, 0

    def __call__(self, frame: np.ndarray) -> list[dict]:
        """Moving areas as detection dicts (class_id -1, class_name 'motion'), in frame pixels."""
        size = (frame.shape[1], frame.shape[0])
        if self.detector is None or size != self.size:
            self._reset(size)
        x1, y1, x2, y2 = self.px
        moving, area = self.detector(frame[y1:y2, x1:x2])
        self.frames += 1
        if area / self.zone_area > SCENE_CHANGE_FRAC:
            self._reset(size)  # learn the new scene instead of calling all of it movement
            return []
        if self.frames <= MOTION_WARMUP:
            return []
        self._note_peak(100.0 * area / self.zone_area)
        if not moving:
            return []
        return [{"class_id": -1, "class_name": MOTION, "conf": 0.0, "track_id": None,
                 "bbox": [float(x1 + a), float(y1 + b), float(x1 + c), float(y1 + d)]}
                for a, b, c, d in self.detector.boxes]


    def _note_peak(self, pct: float, now: float | None = None) -> None:
        now = time.time() if now is None else now
        self.peaks.append((now, pct))
        while self.peaks and now - self.peaks[0][0] > PEAK_WINDOW_S:
            self.peaks.popleft()

    def peak_pct(self) -> float:
        """The largest moving area in the last minute, as % of the zone, whether or not it was big enough."""
        cutoff = time.time() - PEAK_WINDOW_S
        return round(max((p for t, p in self.peaks if t >= cutoff), default=0.0), 3)


def draw_zone(img: np.ndarray, zone) -> np.ndarray:
    if zone and tuple(zone) != (0, 0, 1, 1):
        h, w = img.shape[:2]
        left, top, right, bottom = zone
        cv2.rectangle(img, (int(left * w), int(top * h)), (int(right * w), int(bottom * h)), (63, 210, 255), 2,
                      cv2.LINE_AA)
    return img


def write_jpeg(path: Path, img: np.ndarray, quality: int = 85) -> None:
    """Atomic: write a temp file, then rename, so the web never serves half a picture."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        return
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(jpg.tobytes())
    os.replace(tmp, path)


StatusFn = Callable[[dict], None]
EventFn = Callable[[float, np.ndarray, np.ndarray, list[dict]], "tuple[object, Path | None] | None"]
ClipFn = Callable[[object, bool, str], None]


def run_camera(source: Source, cfg: CameraConfig, on_status: StatusFn, on_event: EventFn, on_clip: ClipFn,
               should_stop: Callable[[], bool], device: str | None = None, model=None) -> None:
    """Run until should_stop(). on_event(t, frame, annotated, dets) saves the alert and returns (key, clip path)
    or None; on_clip(key, ok, error) is called when that clip is written. All callbacks run in this thread."""
    from .detect import _parse
    from .device import precision_kwargs, resolve_device

    motion_mode = cfg.trigger == MOTION
    if model is None and cfg.weights:  # motion-only cameras may have no model
        from ultralytics import YOLO

        model = YOLO(cfg.weights)
    device = device or resolve_device()
    reader = FrameReader(source, buffer_s=cfg.pre_s + cfg.post_s + 10, buffer_fps=cfg.buffer_fps)
    trigger = AlertTrigger(cfg.classes, cfg.min_hits, cfg.window, cfg.cooldown_s, cfg.zone)
    mtrigger = MotionTrigger(cfg.min_hits, cfg.window, cfg.cooldown_s, cfg.motion_still_s) if motion_mode else None
    watch = MotionWatch(cfg) if motion_mode else None
    kw = dict(conf=cfg.conf, imgsz=cfg.imgsz, classes=cfg.classes or None, device=device, verbose=False,
              **precision_kwargs(device))
    interval = 1.0 / max(0.1, cfg.sample_fps)
    seq, analysed, n_rate, t_rate = 0, 0, 0, time.time()
    next_t = last_preview = last_status = 0.0
    fps_analysed = 0.0
    recorders: list[ClipRecorder] = []
    reader.start()

    def status(force=False):
        nonlocal last_status
        now = time.time()
        if force or now - last_status >= cfg.status_every_s:
            last_status = now
            on_status({"state": reader.state, "error": reader.error, "fps_in": reader.fps_in,
                       "fps_analysed": fps_analysed, "size": reader.size,
                       "motion_peak_pct": watch.peak_pct() if watch is not None else None})

    def reap(wait=False):
        for rec in list(recorders):
            if wait:
                rec.finish_now()
                rec.join(timeout=60)
            if not rec.is_alive():
                recorders.remove(rec)
                on_clip(rec.key, rec.ok, rec.error)

    try:
        status(force=True)
        while not should_stop():
            got = reader.wait_frame(seq, timeout=1.0)
            now = time.time()
            if got and now >= next_t:
                seq, t, frame = got
                next_t = max(next_t + interval, now) if next_t else now + interval
                size = (frame.shape[1], frame.shape[0])
                if motion_mode:
                    moving = watch(frame)
                    objects = []
                    if moving and model is not None:  # the model only looks at frames that moved
                        r = model(frame, **kw)[0]
                        objects = trigger.matching(_parse(r, model.names, analysed, None, tracked=False), size)
                    dets = moving + objects
                    fired = mtrigger.feed(t, bool(moving),
                                          confirmed=bool(objects) or not cfg.motion_require_object)
                    hit = dets if fired else None
                else:
                    r = model.track(frame, persist=True, tracker=f"{cfg.tracker}.yaml", **kw)[0]
                    dets = _parse(r, model.names, analysed, None, tracked=True)
                    hit = trigger.feed(t, dets, size)
                analysed += 1
                n_rate += 1
                if now - t_rate >= 5.0:
                    fps_analysed, n_rate, t_rate = round(n_rate / (now - t_rate), 2), 0, now
                if hit or now - last_preview >= cfg.preview_every_s:
                    annotated = annotate(frame, dets, trigger.zone)
                    if now - last_preview >= cfg.preview_every_s:
                        last_preview = now
                        write_jpeg(cfg.out_dir / "latest.jpg", annotated, quality=75)
                    if hit:
                        res = on_event(t, frame, annotate(frame, hit, trigger.zone), hit)
                        if res and res[1] is not None and (cfg.pre_s + cfg.post_s) > 0:
                            rec = ClipRecorder(reader, t, cfg.pre_s, cfg.post_s, res[1], key=res[0])
                            rec.start()
                            recorders.append(rec)
            elif got:
                seq = got[0]  # skip frames between analyses; the reader buffers them for clips
            reap()
            status(force=reader.state != LIVE and now - last_status >= 1.0)
    finally:
        reader.stop()
        reap(wait=True)
        reader.join(timeout=5)
