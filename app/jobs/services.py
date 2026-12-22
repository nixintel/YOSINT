from django.core.exceptions import PermissionDenied
from django.utils import timezone

from mlmodels.models import MLModel

from .models import Job
from .schemas import DetectParams, KeyframeParams, PanoramaParams, SatelliteParams

DETECT_TASKS = ("detect", "segment")
SATELLITE_TASKS = ("obb", "detect", "segment")


class JobRejected(Exception):
    pass


def detect_models_for(user):
    return MLModel.visible_to(user).filter(task__in=DETECT_TASKS)


def satellite_models_for(user) -> list[MLModel]:
    """OBB models first (they suit overhead imagery), then ordinary detection models."""
    return sorted(MLModel.visible_to(user).filter(task__in=SATELLITE_TASKS),
                  key=lambda m: (m.task != "obb", not m.is_bundled, m.name.lower()))


def _resolve_model(user, model_id, classes: list[int], tasks=DETECT_TASKS, default="detect") -> MLModel:
    model = (MLModel.visible_to(user).filter(task__in=tasks, pk=model_id).first() if model_id
             else MLModel.default_for(default))
    if model is None:
        raise JobRejected("Model not found, or not ready yet. Check the Models page.")
    valid_ids = {int(k) for k in model.class_names}
    bad = [c for c in classes if c not in valid_ids]
    if bad:
        raise JobRejected(f"Class ids {bad} do not exist in '{model.name}'.")
    return model


def _create(user, asset, job_type: str, model: MLModel, params, batch=None) -> Job:
    if not asset.project.can_edit(user):
        raise PermissionDenied("You have read-only access to this project.")
    params = params.model_copy(update={"model_id": model.id})
    return Job.objects.create(
        project=asset.project, asset=asset, model=model, type=job_type, created_by=user, batch=batch,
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
        src = Job.objects.filter(pk=params.keyframe_job_id, asset=asset, type__in=(Job.KEYFRAMES, Job.DETECT),
                                 status=Job.DONE).first()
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


def create_satellite_jobs(user, assets, params: SatelliteParams) -> list[Job]:
    """One tiled-detection run per image (same settings for all). Limited by the global batch size."""
    from sitesettings.models import SiteSettings

    assets = list(assets)
    if not assets:
        raise JobRejected("Choose at least one image.")
    limit = SiteSettings.load().max_satellite_images
    if len(assets) > limit:
        raise JobRejected(f"You can analyse up to {limit} images at once (chosen: {len(assets)}).")
    for a in assets:
        if not a.project.can_edit(user):
            raise PermissionDenied("You have read-only access to this project.")
        if a.is_video:
            raise JobRejected(f"{a.original_name} is a video. Satellite analysis works on images.")
    model = _resolve_model(user, params.model_id, params.classes, tasks=SATELLITE_TASKS, default="obb")
    from .tasks import run_satellite

    import uuid

    batch = uuid.uuid4() if len(assets) > 1 else None
    return [_enqueue(_create(user, a, Job.SATELLITE, model, params, batch=batch), run_satellite) for a in assets]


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


def create_export_job(user, project, params) -> Job:
    """A ZIP of the project (or the part with one tag). Anyone who can open the project can export it."""
    if not project.role_for(user):
        raise PermissionDenied
    if params.tag and not project.tags.filter(name__iexact=params.tag).exists():
        raise JobRejected(f"The project has no tag called '{params.tag}'.")
    if not (params.include_originals or params.include_runs):
        raise JobRejected("Choose the original files, the analysis runs, or both.")
    job = Job.objects.create(project=project, type=Job.EXPORT, created_by=user, params=params.model_dump(mode="json"))
    from .tasks import run_export

    return _enqueue(job, run_export)


MAX_FETCH_URLS = 10


def create_fetch_jobs(user, project, urls: list[str], start_s=None, end_s=None) -> list[Job]:
    """Download videos from web pages into the project (one job per link). Off unless the site setting
    allow_url_import is on. start_s / end_s (seconds or m:ss) download only that part of each video."""
    from sitesettings.models import SiteSettings
    from vision.fetch import FetchError, check_media_url, parse_time

    if not project.can_edit(user):
        raise PermissionDenied("You have read-only access to this project.")
    if not SiteSettings.load().allow_url_import:
        raise JobRejected("Adding videos from links is turned off on this server.")
    try:
        start, end = parse_time(start_s), parse_time(end_s)
    except FetchError as exc:
        raise JobRejected(str(exc))
    if start is not None and end is not None and end <= start:
        raise JobRejected("The end time must be after the start time.")
    seen, clean = set(), []
    for raw in urls:
        raw = (raw or "").strip()
        if not raw or raw in seen:
            continue
        seen.add(raw)
        try:
            clean.append(check_media_url(raw))
        except FetchError as exc:
            raise JobRejected(f"{raw[:80]}: {exc}")
    if not clean:
        raise JobRejected("Paste the link of at least one video.")
    if len(clean) > MAX_FETCH_URLS:
        raise JobRejected(f"Add up to {MAX_FETCH_URLS} links at once.")
    from .tasks import run_fetch

    return [_enqueue(Job.objects.create(project=project, type=Job.FETCH, created_by=user, message="Waiting",
                                        params={"url": u, "start_s": start, "end_s": end}), run_fetch)
            for u in clean]
