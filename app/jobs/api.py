from datetime import datetime
from uuid import UUID

from ninja import Router, Schema
from ninja.errors import HttpError

from assets.access import get_asset
from mlmodels.models import MLModel

from .access import get_job
from .schemas import DetectParams, TimelineParams
from .services import JobRejected, cancel_job, create_detect_job

router = Router()


class JobOut(Schema):
    id: UUID
    project_id: UUID
    asset_id: UUID | None
    type: str
    status: str
    progress: float
    message: str
    params: dict
    model_snapshot: dict
    result: dict
    device: str
    error: str
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None


class DetectIn(Schema):
    asset_id: UUID
    params: DetectParams = DetectParams()


class DetectionOut(Schema):
    frame_idx: int
    t_s: float | None
    class_id: int
    class_name: str
    conf: float
    x1: float
    y1: float
    x2: float
    y2: float
    track_id: int | None


class ModelOut(Schema):
    id: UUID
    name: str
    task: str
    status: str
    scope: str
    bundled_name: str
    class_names: dict
    sha256: str


@router.get("/models", response=list[ModelOut], tags=["models"])
def list_models(request):
    return MLModel.visible_to(request.user)


@router.post("/jobs/detect", response={201: JobOut})
def start_detect(request, payload: DetectIn):
    asset = get_asset(request.user, payload.asset_id, write=True)
    try:
        return 201, create_detect_job(request.user, asset, payload.params)
    except JobRejected as exc:
        raise HttpError(400, str(exc))


@router.get("/jobs/{job_id}", response=JobOut)
def job_status(request, job_id: UUID):
    return get_job(request.user, job_id)


@router.get("/jobs/{job_id}/detections", response=list[DetectionOut])
def job_detections(request, job_id: UUID, limit: int = 1000, offset: int = 0, class_name: str | None = None):
    qs = get_job(request.user, job_id).detections.all()
    if class_name:
        qs = qs.filter(class_name=class_name)
    limit = max(1, min(limit, 10000))
    return qs[offset: offset + limit]


@router.post("/jobs/{job_id}/cancel", response=JobOut)
def job_cancel(request, job_id: UUID):
    job = get_job(request.user, job_id, write=True)
    cancel_job(job)
    job.refresh_from_db()
    return job


@router.get("/jobs/{job_id}/timeline")
def job_timeline(request, job_id: UUID):
    """Objects on the video timeline (after stitching/merging) plus per-second counts per class."""
    from django.urls import reverse

    from .timeline import timeline_payload

    job = get_job(request.user, job_id)
    if not (job.result or {}).get("timeline"):
        raise HttpError(404, "This job has no timeline (only finished video jobs do).")
    data = timeline_payload(job, lambda k: reverse("jobs:thumb", args=[job.pk, k]))
    data["params"] = job.result["timeline"].get("params")
    return data


@router.post("/jobs/{job_id}/timeline")
def rebuild_timeline(request, job_id: UUID, params: TimelineParams):
    """Rebuild the timeline with different merge/stitch settings (no re-detection needed)."""
    from .models import Job
    from .timeline import compute_and_store_timeline

    job = get_job(request.user, job_id, write=True)
    if job.status != Job.DONE or not (job.asset and job.asset.is_video):
        raise HttpError(400, "Only finished video jobs have a timeline.")
    tl = compute_and_store_timeline(job, params)
    return {"n_objects": tl["n_objects"], "classes": tl["classes"], "params": tl["params"]}
