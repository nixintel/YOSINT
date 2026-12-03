from django.core.exceptions import PermissionDenied
from django.utils import timezone

from mlmodels.models import MLModel

from .models import Job
from .schemas import DetectParams, KeyframeParams, PanoramaParams

DETECT_TASKS = ("detect", "segment")


class JobRejected(Exception):
    pass


def detect_models_for(user):
    return MLModel.visible_to(user).filter(task__in=DETECT_TASKS)


def _resolve_model(user, model_id, classes: list[int]) -> MLModel:
    model = detect_models_for(user).filter(pk=model_id).first() if model_id else MLModel.default_for("detect")
    if model is None:
        raise JobRejected("Model not found, or not ready yet. Check the Models page.")
    valid_ids = {int(k) for k in model.class_names}
    bad = [c for c in classes if c not in valid_ids]
    if bad:
        raise JobRejected(f"Class ids {bad} do not exist in '{model.name}'.")
    return model


def _create(user, asset, job_type: str, model: MLModel, params) -> Job:
    if not asset.project.can_edit(user):
        raise PermissionDenied("You have read-only access to this project.")
    params = params.model_copy(update={"model_id": model.id})
    return Job.objects.create(
        project=asset.project, asset=asset, model=model, type=job_type, created_by=user,
        params=params.model_dump(mode="json"),
        model_snapshot={"name": model.name, "file": model.original_name, "sha256": model.sha256, "task": model.task},
    )


def _enqueue(job: Job, task) -> Job:
    r = task.delay(str(job.id))
    Job.objects.filter(pk=job.pk).update(celery_id=r.id or "")
    return job


def create_detect_job(user, asset, params: DetectParams) -> Job:
    if not asset.project.can_edit(user):
        raise PermissionDenied("You have read-only access to this project.")
    model = _resolve_model(user, params.model_id, params.classes)
    from .tasks import run_detect

    return _enqueue(_create(user, asset, Job.DETECT, model, params), run_detect)


def create_keyframe_job(user, asset, params: KeyframeParams) -> Job:
    if not asset.project.can_edit(user):
        raise PermissionDenied("You have read-only access to this project.")
    if not asset.is_video:
        raise JobRejected("Keyframes can only be extracted from videos.")
    model = _resolve_model(user, params.model_id, params.classes)
    from .tasks import run_keyframes

    return _enqueue(_create(user, asset, Job.KEYFRAMES, model, params), run_keyframes)


def create_panorama_job(user, asset, params: PanoramaParams) -> Job:
    """A panorama from a video (frames every interval_s) or from chosen keyframes of a keyframes run."""
    if not asset.project.can_edit(user):
        raise PermissionDenied("You have read-only access to this project.")
    if not asset.is_video:
        raise JobRejected("Panoramas are made from videos.")
    if params.source == "keyframes":
        src = Job.objects.filter(pk=params.keyframe_job_id, asset=asset, type=Job.KEYFRAMES, status=Job.DONE).first()
        if src is None:
            raise JobRejected("That keyframes run was not found for this video.")
        found = set(src.keyframes.filter(number__in=params.keyframes).values_list("number", flat=True))
        if len(found) < 2:
            raise JobRejected("Choose at least two keyframes to stitch.")
        params = params.model_copy(update={"keyframes": sorted(found)})
    elif asset.duration_s and params.start_s >= asset.duration_s:
        raise JobRejected(f"The start time is after the end of the video ({asset.duration_s:.1f} s).")
    model = _resolve_model(user, params.model_id, params.mask_classes if params.mask_objects else [])
    from .tasks import run_panorama

    return _enqueue(_create(user, asset, Job.PANORAMA, model, params), run_panorama)


def cancel_job(job: Job):
    if job.status == Job.QUEUED:
        from config.celery import app

        if job.celery_id:
            app.control.revoke(job.celery_id)
        Job.objects.filter(pk=job.pk).update(status=Job.CANCELLED, finished_at=timezone.now(), message="Cancelled")
    elif job.status == Job.RUNNING:
        Job.objects.filter(pk=job.pk, status=Job.RUNNING).update(status=Job.CANCELLING, message="Cancelling…")


def eta_seconds(asset, params, bench_fps: float | None, stride_attr: str = "vid_stride") -> float | None:
    """Rough upper estimate from the worker benchmark (measured at 640 px)."""
    if not bench_fps:
        return None
    fps = bench_fps * (640 / params.imgsz) ** 2
    stride = max(getattr(params, stride_attr, 1) or 1, 1)
    frames = 1 if asset.kind == "image" else (asset.frame_count or 0) / stride
    return frames / max(fps, 0.1)
