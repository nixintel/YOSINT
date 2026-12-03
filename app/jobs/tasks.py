"""Celery tasks: the only place that touches both Django and the vision package."""

import logging
import shutil
from pathlib import Path

from celery import shared_task
from django.conf import settings
from django.utils import timezone

log = logging.getLogger(__name__)
BATCH = 5000


@shared_task(bind=True, name="jobs.run_detect", acks_late=True)
def run_detect(self, job_id: str):
    from vision import detect as vd
    from vision.device import resolve_device

    from .models import Detection, Job

    job = Job.objects.select_related("asset", "model").get(pk=job_id)
    if job.status != Job.QUEUED:
        return  # cancelled before it started, or a duplicate delivery
    device = resolve_device()
    Job.objects.filter(pk=job.pk).update(status=Job.RUNNING, started_at=timezone.now(), device=device,
                                         message="Loading model", progress=0.0)
    asset = job.asset
    src = Path(settings.MEDIA_ROOT) / asset.file.name
    p = job.params
    params = vd.DetectParams(conf=p["conf"], imgsz=p["imgsz"], classes=p.get("classes") or None,
                             vid_stride=p.get("vid_stride", 1), track=p.get("track", True) and asset.is_video,
                             tracker=p.get("tracker", "bytetrack"))

    def progress(frac, msg):
        Job.objects.filter(pk=job.pk, status=Job.RUNNING).update(progress=round(frac, 4), message=msg[:255])

    def cancelled():
        return Job.objects.filter(pk=job.pk, status=Job.CANCELLING).exists()

    shutil.rmtree(job.output_dir, ignore_errors=True)
    try:
        if asset.is_video:
            res = vd.detect_video(src, job.model.worker_path(), params, device, job.output_dir, progress, cancelled)
        else:
            res = vd.detect_image(src, job.model.worker_path(), params, device, job.output_dir, progress)
    except vd.Cancelled:
        shutil.rmtree(job.output_dir, ignore_errors=True)
        Job.objects.filter(pk=job.pk).update(status=Job.CANCELLED, finished_at=timezone.now(), message="Cancelled")
        return
    except Exception as exc:
        log.exception("Detection job %s failed", job_id)
        Job.objects.filter(pk=job.pk).update(status=Job.FAILED, finished_at=timezone.now(),
                                             error=f"{exc.__class__.__name__}: {exc}"[:4000], message="Failed")
        return

    Job.objects.filter(pk=job.pk).update(message="Saving detections")
    job.detections.all().delete()
    rows = (Detection(job_id=job.pk, frame_idx=d["frame_idx"], t_s=d["t_s"], class_id=d["class_id"],
                      class_name=d["class_name"][:100], conf=d["conf"], x1=d["bbox"][0], y1=d["bbox"][1],
                      x2=d["bbox"][2], y2=d["bbox"][3], track_id=d["track_id"]) for d in res.detections)
    batch = []
    for row in rows:
        batch.append(row)
        if len(batch) >= BATCH:
            Detection.objects.bulk_create(batch)
            batch = []
    if batch:
        Detection.objects.bulk_create(batch)

    result = vd.summarise(res.detections, tracked=params.track)
    result.update(outputs=res.outputs, frames_total=res.frames_total, frames_processed=res.frames_processed,
                  seconds=res.seconds, fps_processed=res.fps_processed)

    if asset.is_video and res.detections:
        from vision.crops import extract_video_thumbs
        from vision.timeline import best_detections_per_track

        from .schemas import timeline_defaults
        from .timeline import compute_and_store_timeline

        Job.objects.filter(pk=job.pk).update(message="Building timeline")
        try:
            result["thumbs"] = extract_video_thumbs(src, best_detections_per_track(res.detections),
                                                    job.output_dir / "thumbs")
        except Exception:  # thumbnails are nice-to-have; never fail the job over them
            log.exception("Thumbnail extraction failed for job %s", job_id)
            result["thumbs"] = {}
        Job.objects.filter(pk=job.pk).update(result=result)
        compute_and_store_timeline(job, timeline_defaults(), dets=res.detections)
        job.refresh_from_db(fields=["result"])
        result = job.result

    Job.objects.filter(pk=job.pk).update(status=Job.DONE, progress=1.0, message="Done", result=result,
                                         finished_at=timezone.now())
