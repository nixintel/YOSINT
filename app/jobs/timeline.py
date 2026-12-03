"""Build and store a video job's timeline. Runs in the worker after detection, and in the web
container when the user changes the timeline settings (pure Python, takes well under a second
for typical clips)."""

from django.db import transaction

from vision.timeline import TimelineParams as VTimelineParams
from vision.timeline import build_timeline

from .models import Job, TrackedObject
from .schemas import TimelineParams

FIELDS = ["frame_idx", "t_s", "class_id", "class_name", "conf", "x1", "y1", "x2", "y2", "track_id"]


def load_detections(job: Job) -> list[dict]:
    out = []
    for r in job.detections.values_list(*FIELDS).iterator(chunk_size=10000):
        d = dict(zip(FIELDS, r))
        d["bbox"] = [d.pop("x1"), d.pop("y1"), d.pop("x2"), d.pop("y2")]
        out.append(d)
    return out


def compute_and_store_timeline(job: Job, params: TimelineParams, dets: list[dict] | None = None) -> dict:
    asset = job.asset
    if not asset or not asset.is_video:
        raise ValueError("Timelines are only available for videos.")
    dets = dets if dets is not None else load_detections(job)
    tl = build_timeline(
        dets, duration_s=asset.duration_s or 0, fps=asset.fps or 25, frame_w=asset.width or 0,
        frame_h=asset.height or 0, vid_stride=job.params.get("vid_stride", 1),
        tracked=bool(job.params.get("track")), params=VTimelineParams(**params.model_dump()),
    )
    objects = tl.pop("objects")
    with transaction.atomic():
        job.tracked_objects.all().delete()
        TrackedObject.objects.bulk_create([
            TrackedObject(job=job, object_id=o["id"], class_id=o["class_id"], class_name=o["class_name"][:100],
                          start_t=o["start"], end_t=o["end"], duration_s=o["duration"], segments=o["segments"],
                          max_conf=o["max_conf"], n_detections=o["detections"], raw_track_ids=o["raw_track_ids"],
                          best=o["best"])
            for o in objects
        ], batch_size=2000)
        job.refresh_from_db(fields=["result"])
        result = dict(job.result or {})
        result["timeline"] = {**tl, "n_objects": len(objects)}
        Job.objects.filter(pk=job.pk).update(result=result)
        job.result = result
    return result["timeline"]


def timeline_payload(job: Job, thumb_url) -> dict:
    """Everything the timeline UI needs, as JSON-able data."""
    tl = (job.result or {}).get("timeline") or {}
    thumbs = (job.result or {}).get("thumbs") or {}
    objects = []
    for o in job.tracked_objects.all():
        key = o.thumb_key
        objects.append({
            "id": o.object_id, "class": o.class_name, "start": o.start_t, "end": o.end_t,
            "duration": o.duration_s, "segments": o.segments, "max_conf": o.max_conf,
            "detections": o.n_detections, "tracks": o.raw_track_ids,
            "thumb": thumb_url(key) if key in thumbs else None,
        })
    return {
        "duration": tl.get("duration_s") or (job.asset.duration_s if job.asset else 0),
        "tracked": tl.get("tracked", False),
        "classes": [c["name"] for c in tl.get("classes", [])],
        "counts": tl.get("counts", {}),
        "objects": objects,
    }


TIMELINE_CSV_HEADER = ["object_id", "class", "start_s", "end_s", "visible_s", "max_conf", "detections",
                       "raw_track_ids", "segments"]


def timeline_csv_row(o: TrackedObject) -> list:
    return [o.object_id, o.class_name, o.start_t, o.end_t, o.duration_s, o.max_conf, o.n_detections,
            " ".join(map(str, o.raw_track_ids)), " ".join(f"{s:.2f}-{e:.2f}" for s, e in o.segments)]
