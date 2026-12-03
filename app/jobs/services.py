from django.core.exceptions import PermissionDenied
from django.utils import timezone

from mlmodels.models import MLModel

from .models import Job
from .schemas import DetectParams

DETECT_TASKS = ("detect", "segment")


class JobRejected(Exception):
    pass


def detect_models_for(user):
    return MLModel.visible_to(user).filter(task__in=DETECT_TASKS)


def create_detect_job(user, asset, params: DetectParams) -> Job:
    if not asset.project.can_edit(user):
        raise PermissionDenied("You have read-only access to this project.")
    models_qs = detect_models_for(user)
    model = models_qs.filter(pk=params.model_id).first() if params.model_id else MLModel.default_for("detect")
    if model is None:
        raise JobRejected("Model not found, or not ready yet. Check the Models page.")
    valid_ids = {int(k) for k in model.class_names}
    bad = [c for c in params.classes if c not in valid_ids]
    if bad:
        raise JobRejected(f"Class ids {bad} do not exist in '{model.name}'.")
    params = params.model_copy(update={"model_id": model.id})
    job = Job.objects.create(
        project=asset.project, asset=asset, model=model, type=Job.DETECT, created_by=user,
        params=params.model_dump(mode="json"),
        model_snapshot={"name": model.name, "file": model.original_name, "sha256": model.sha256, "task": model.task},
    )
    from .tasks import run_detect

    r = run_detect.delay(str(job.id))
    Job.objects.filter(pk=job.pk).update(celery_id=r.id or "")
    return job


def cancel_job(job: Job):
    if job.status == Job.QUEUED:
        from config.celery import app

        if job.celery_id:
            app.control.revoke(job.celery_id)
        Job.objects.filter(pk=job.pk).update(status=Job.CANCELLED, finished_at=timezone.now(), message="Cancelled")
    elif job.status == Job.RUNNING:
        Job.objects.filter(pk=job.pk, status=Job.RUNNING).update(status=Job.CANCELLING, message="Cancelling…")


def eta_seconds(asset, params: DetectParams, bench_fps: float | None) -> float | None:
    """Rough estimate from the worker benchmark (measured at 640 px)."""
    if not bench_fps:
        return None
    fps = bench_fps * (640 / params.imgsz) ** 2
    frames = 1 if asset.kind == "image" else (asset.frame_count or 0) / max(params.vid_stride, 1)
    return frames / max(fps, 0.1)
