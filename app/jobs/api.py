from datetime import datetime
from uuid import UUID

from ninja import Router, Schema
from ninja.errors import HttpError

from assets.access import get_asset
from mlmodels.models import MLModel

from .access import get_job
from .schemas import DetectParams, KeyframeParams, PanoramaParams, SatelliteParams, TimelineParams
from .services import JobRejected, cancel_job, create_detect_job, create_keyframe_job, create_panorama_job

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


@router.get("/jobs/{uuid:job_id}", response=JobOut)
def job_status(request, job_id: UUID):
    return get_job(request.user, job_id)


@router.get("/jobs/{uuid:job_id}/detections", response=list[DetectionOut])
def job_detections(request, job_id: UUID, limit: int = 1000, offset: int = 0, class_name: str | None = None):
    qs = get_job(request.user, job_id).detections.all()
    if class_name:
        qs = qs.filter(class_name=class_name)
    limit = max(1, min(limit, 10000))
    return qs[offset: offset + limit]


@router.post("/jobs/{uuid:job_id}/cancel", response=JobOut)
def job_cancel(request, job_id: UUID):
    job = get_job(request.user, job_id, write=True)
    cancel_job(job)
    job.refresh_from_db()
    return job


@router.get("/jobs/{uuid:job_id}/timeline")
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


@router.post("/jobs/{uuid:job_id}/timeline")
def rebuild_timeline(request, job_id: UUID, params: TimelineParams):
    """Rebuild the timeline with different merge/stitch settings (no re-detection needed)."""
    from .models import Job
    from .timeline import compute_and_store_timeline

    job = get_job(request.user, job_id, write=True)
    if job.status != Job.DONE or not (job.asset and job.asset.is_video):
        raise HttpError(400, "Only finished video jobs have a timeline.")
    tl = compute_and_store_timeline(job, params)
    return {"n_objects": tl["n_objects"], "classes": tl["classes"], "params": tl["params"]}


class KeyframesIn(Schema):
    asset_id: UUID
    params: KeyframeParams = KeyframeParams()


@router.post("/jobs/keyframes", response={201: JobOut})
def start_keyframes(request, payload: KeyframesIn):
    asset = get_asset(request.user, payload.asset_id, write=True)
    try:
        return 201, create_keyframe_job(request.user, asset, payload.params)
    except JobRejected as exc:
        raise HttpError(400, str(exc))


@router.get("/jobs/{uuid:job_id}/keyframes")
def job_keyframes(request, job_id: UUID, limit: int = 500, offset: int = 0):
    """Keyframes with their detected objects; image paths are served from /jobs/{id}/file/<path>."""
    from django.urls import reverse

    job = get_job(request.user, job_id)
    limit = max(1, min(limit, 5000))
    out = []
    for kf in job.keyframes.prefetch_related("crops__group")[offset: offset + limit]:
        url = lambda rel: reverse("jobs:file", args=[job.pk, rel]) if rel else None  # noqa: E731
        out.append({
            "number": kf.number, "t_s": kf.t_s, "frame_idx": kf.frame_idx, "image": url(kf.image),
            "annotated": url(kf.annotated), "classes": kf.classes,
            "objects": [{"id": c.pk, "class": c.class_name, "conf": c.conf, "bbox": c.bbox, "crop": url(c.image),
                         "group": c.group.number if c.group else None} for c in kf.crops.all()],
        })
    return out


class PanoramaIn(Schema):
    asset_id: UUID
    params: PanoramaParams = PanoramaParams()


@router.post("/jobs/panorama", response={201: JobOut})
def start_panorama(request, payload: PanoramaIn):
    """Stitch a panorama from a video (a frame every interval_s) or from chosen keyframes (source=keyframes)."""
    asset = get_asset(request.user, payload.asset_id, write=True)
    try:
        return 201, create_panorama_job(request.user, asset, payload.params)
    except JobRejected as exc:
        raise HttpError(400, str(exc))


@router.get("/jobs/{uuid:job_id}/panorama")
def job_panorama(request, job_id: UUID):
    """The stitched image and how each frame was used (or why it wasn't)."""
    from django.urls import reverse

    from .models import Job

    job = get_job(request.user, job_id)
    if job.type != Job.PANORAMA:
        raise HttpError(404, "Not a panorama job.")
    pano = getattr(job, "panorama", None) if job.status == Job.DONE else None
    url = lambda rel: reverse("jobs:file", args=[job.pk, rel])  # noqa: E731
    return {
        "status": job.status, "error": job.error, "hint": (job.result or {}).get("hint"),
        "image": url(pano.image) if pano else None,
        "width": pano.width if pano else None, "height": pano.height if pano else None,
        "warnings": (job.result or {}).get("warnings", []),
        "frames": [{**f, "thumb": url(f"frames/f{f['n']:03d}.jpg")} for f in (job.result or {}).get("frames", [])],
    }


class SatelliteIn(Schema):
    asset_ids: list[UUID]
    params: SatelliteParams = SatelliteParams()


@router.post("/jobs/satellite", response={201: list[JobOut]})
def start_satellite(request, payload: SatelliteIn):
    """Tiled (OBB) detection on one or more images, one run each (up to the global batch limit)."""
    from django.core.exceptions import PermissionDenied

    from assets.models import MediaAsset

    from .services import create_satellite_jobs

    assets = [get_asset(request.user, a, write=True) for a in dict.fromkeys(payload.asset_ids)]
    if any(a.kind != MediaAsset.IMAGE for a in assets):
        raise HttpError(400, "Satellite analysis works on images only.")
    try:
        return 201, create_satellite_jobs(request.user, assets, payload.params)
    except JobRejected as exc:
        raise HttpError(400, str(exc))
    except PermissionDenied as exc:
        raise HttpError(403, str(exc))


class SatDetectionOut(Schema):
    id: int
    class_id: int
    class_name: str
    conf: float
    x1: float
    y1: float
    x2: float
    y2: float
    angle: float | None
    polygon: list | None
    length_m: float | None
    width_m: float | None
    lon: float | None
    lat: float | None
    geo_polygon: list | None


@router.get("/jobs/{uuid:job_id}/satellite", response=list[SatDetectionOut])
def satellite_detections(request, job_id: UUID, limit: int = 1000, offset: int = 0, class_name: str | None = None):
    """Detections of a satellite run with rotated outlines, size in metres and coordinates (when available)."""
    from .models import Job

    job = get_job(request.user, job_id)
    if job.type != Job.SATELLITE:
        raise HttpError(404, "Not a satellite run.")
    qs = job.detections.all().order_by("-conf")
    if class_name:
        qs = qs.filter(class_name=class_name)
    limit = max(1, min(limit, 10000))
    return qs[offset: offset + limit]


@router.get("/jobs/{uuid:job_id}/geojson")
def satellite_geojson(request, job_id: UUID):
    """Detections as a GeoJSON FeatureCollection (WGS84). Only for georeferenced images (GeoTIFF)."""
    from vision.geo import geojson

    from .models import Job

    job = get_job(request.user, job_id)
    if job.type != Job.SATELLITE or job.status != Job.DONE or not (job.result or {}).get("geo"):
        raise HttpError(404, "Only finished satellite runs on georeferenced images have GeoJSON.")
    rows = job.detections.exclude(geo_polygon=None).values("id", "class_id", "class_name", "conf", "angle",
                                                           "length_m", "width_m", "lon", "lat", "geo_polygon")
    return geojson(list(rows), {"job_id": str(job.pk), "asset": job.asset.original_name,
                                "asset_sha256": job.asset.sha256, "model": job.model_snapshot.get("name")})
