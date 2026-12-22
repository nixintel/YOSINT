"""What runs inside each camera's own process (started by the run_streams supervisor).

This is the only place that touches both Django and vision.stream, like jobs/tasks.py does for Celery jobs.
"""

from __future__ import annotations

import logging
import os
import signal
import threading
from datetime import datetime, timezone as dt_timezone

log = logging.getLogger("cameras.worker")


def fresh_db() -> None:
    """Drop database connections that the server closed (this process lives for days). Skipped inside a
    transaction, where closing would break it (only the case in tests)."""
    from django.db import close_old_connections, connection

    if not connection.in_atomic_block:
        close_old_connections()


def event_labels(dets: list[dict]) -> list[str]:
    """What an alert is about: the classes seen, with "motion" first for a movement alert."""
    names = sorted({d["class_name"] for d in dets if d["class_id"] >= 0})
    return (["motion"] if any(d["class_id"] < 0 for d in dets) else []) + names


def camera_main(camera_id: str) -> None:
    """Process entry point. Must be importable by name: the supervisor uses the 'spawn' start method."""
    os.environ.setdefault("DJANGO_SETTINGS_MODULE", "config.settings")
    import django

    django.setup()
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    run(camera_id, stop.is_set)


def run(camera_id: str, should_stop, source=None, model=None, device=None) -> None:
    """Watch one camera until should_stop(). Tests pass a FileSource and a preloaded model."""
    from django.utils import timezone

    from core.crypto import SecretError
    from mlmodels.models import MLModel
    from vision.probe import headers_blob, redact
    from vision.sources import StreamSiteSource, UrlSource, UsbSource
    from vision.stream import LIVE, CameraConfig, run_camera, write_jpeg

    from .models import Camera, CameraEvent
    from .services import set_motion_peak

    cam = Camera.objects.select_related("model").get(pk=camera_id)

    def report(**fields):
        fresh_db()
        Camera.objects.filter(pk=cam.pk).update(last_seen=timezone.now(), **fields)

    def idle_with_error(message: str):
        """Show the problem and wait to be stopped; exiting would only make the supervisor restart us."""
        report(state=Camera.ERROR, last_error=message[:500], fps_in=0, fps_analysed=0)
        while not should_stop():
            threading.Event().wait(5)
            report()

    try:
        secrets = cam.get_secrets()
    except SecretError as exc:
        return idle_with_error(str(exc))
    if model is None and cam.needs_model and (cam.model is None or cam.model.status != MLModel.READY):
        return idle_with_error("The camera's model isn't ready. Edit the camera and choose another model.")
    hidden = [secrets.get("password", ""), secrets.get("query", "")]

    if source is None and cam.kind == Camera.SITE:
        source = StreamSiteSource(cam.url)
    elif source is None and cam.kind == Camera.USB:
        source = UsbSource(cam.url)
    elif source is None:
        source = UrlSource(cam.connect_url(secrets), headers_blob(secrets.get("headers", "")), secrets=hidden)
    cfg = CameraConfig(
        weights=cam.model.worker_path() if cam.model else "", out_dir=cam.output_dir, classes=list(cam.classes),
        conf=cam.conf, imgsz=cam.imgsz, sample_fps=cam.sample_fps, zone=tuple(cam.zone) if cam.zone else None,
        min_hits=cam.min_hits, window=cam.window, cooldown_s=cam.cooldown_s, pre_s=cam.pre_s, post_s=cam.post_s,
        trigger=cam.trigger, motion_method=cam.motion_method, motion_area_pct=cam.motion_area_pct,
        motion_still_s=cam.motion_still_s, motion_require_object=cam.motion_require_object)
    want_clip = cfg.pre_s + cfg.post_s > 0

    def on_status(s: dict):
        fields = {"state": s["state"], "last_error": redact(s["error"], hidden)[:500], "fps_in": s["fps_in"],
                  "fps_analysed": s["fps_analysed"]}
        if s["state"] == LIVE:
            fields["last_frame_at"] = timezone.now()
        if s.get("size"):
            fields["frame_width"], fields["frame_height"] = s["size"]
        if s.get("motion_peak_pct") is not None:
            try:
                set_motion_peak(cam.pk, s["motion_peak_pct"])
            except Exception:
                log.exception("Camera %s: saving the motion peak failed", camera_id)
        try:
            report(**fields)
        except Exception:
            log.exception("Camera %s: status update failed", camera_id)

    def on_event(t, frame, annotated, dets):
        try:
            fresh_db()
            h, w = frame.shape[:2]
            ev = CameraEvent(
                camera_id=cam.pk, project_id=cam.project_id,
                started_at=datetime.fromtimestamp(t, tz=dt_timezone.utc),
                class_names=event_labels(dets), max_conf=max((d["conf"] for d in dets if d["class_id"] >= 0),
                                                             default=0.0),
                detections=[{k: d[k] for k in ("class_id", "class_name", "conf", "bbox", "track_id")} for d in dets],
                frame_width=w, frame_height=h, snapshot="snapshot.jpg", annotated="annotated.jpg",
                clip_status=CameraEvent.RECORDING if want_clip else CameraEvent.NONE)
            write_jpeg(ev.output_dir / "snapshot.jpg", frame, quality=90)
            write_jpeg(ev.output_dir / "annotated.jpg", annotated, quality=90)
            ev.save()
            log.info("Camera %s: alert %s (%s)", camera_id, ev.pk, ", ".join(ev.class_names))
            return ev.pk, (ev.output_dir / "clip.mp4") if want_clip else None
        except Exception:
            log.exception("Camera %s: saving an alert failed", camera_id)
            return None

    def on_clip(key, ok: bool, error: str):
        try:
            fresh_db()
            CameraEvent.objects.filter(pk=key).update(
                clip="clip.mp4" if ok else "", clip_status=CameraEvent.READY if ok else CameraEvent.FAILED,
                clip_error=redact(error, hidden)[:500])
        except Exception:
            log.exception("Camera %s: saving a clip failed", camera_id)

    try:
        run_camera(source, cfg, on_status, on_event, on_clip, should_stop, device=device, model=model)
    finally:
        try:
            report(state=Camera.STOPPED, fps_in=0, fps_analysed=0)
        except Exception:
            log.exception("Camera %s: final status update failed", camera_id)
