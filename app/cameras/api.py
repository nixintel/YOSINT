"""Cameras and alerts API. Validation goes through CameraForm, so the API and the web form share one set of rules.
Secrets are write-only: responses only say whether one is saved (has_password etc.)."""

from datetime import datetime
from uuid import UUID

from django.utils import timezone
from ninja import Router, Schema
from ninja.errors import HttpError

from mlmodels.models import MLModel
from projects.access import get_project

from .access import cameras_for, events_for, get_camera, get_event
from .forms import CameraForm
from .models import Camera
from .services import CameraRejected, check_allowed, set_enabled

router = Router()


class CameraIn(Schema):
    name: str | None = None
    url: str | None = None
    username: str | None = None
    password: str | None = None
    query_token: str | None = None
    headers: str | None = None
    clear_secrets: bool = False
    model_id: UUID | None = None
    classes: list[int] | None = None
    conf: float | None = None
    imgsz: int | None = None
    sample_fps: float | None = None
    min_hits: int | None = None
    window: int | None = None
    cooldown_s: int | None = None
    pre_s: int | None = None
    post_s: int | None = None
    zone: list[float] | None = None
    trigger: str | None = None
    motion_method: str | None = None
    motion_area_pct: float | None = None
    motion_still_s: int | None = None
    motion_require_object: bool | None = None


class CameraCreateIn(CameraIn):
    project_id: UUID
    name: str
    url: str


class CameraOut(Schema):
    id: UUID
    project_id: UUID
    name: str
    kind: str
    url: str
    username: str
    has_password: bool
    has_token: bool
    has_headers: bool
    model_id: UUID | None
    classes: list[int]
    conf: float
    imgsz: int
    sample_fps: float
    zone: list[float] | None
    min_hits: int
    window: int
    cooldown_s: int
    pre_s: int
    post_s: int
    trigger: str
    motion_method: str
    motion_area_pct: float
    motion_still_s: int
    motion_require_object: bool
    enabled: bool
    state: str
    last_error: str
    last_seen: datetime | None
    last_frame_at: datetime | None
    fps_in: float
    fps_analysed: float

    @staticmethod
    def resolve_state(obj):
        return obj.display_state

    @staticmethod
    def resolve_has_password(obj):
        return obj.secret_flags()["has_password"]

    @staticmethod
    def resolve_has_token(obj):
        return obj.secret_flags()["has_token"]

    @staticmethod
    def resolve_has_headers(obj):
        return obj.secret_flags()["has_headers"]


class EventOut(Schema):
    id: UUID
    camera_id: UUID
    camera_name: str
    project_id: UUID
    started_at: datetime
    class_names: list[str]
    max_conf: float
    detections: list[dict]
    clip_status: str
    acknowledged_at: datetime | None
    notes: str
    snapshot_url: str
    annotated_url: str
    clip_url: str | None

    @staticmethod
    def resolve_camera_name(obj):
        return obj.camera.name

    @staticmethod
    def resolve_snapshot_url(obj):
        return f"/cameras/alert/{obj.pk}/file/{obj.snapshot}"

    @staticmethod
    def resolve_annotated_url(obj):
        return f"/cameras/alert/{obj.pk}/file/{obj.annotated}"

    @staticmethod
    def resolve_clip_url(obj):
        return f"/cameras/alert/{obj.pk}/file/{obj.clip}" if obj.clip else None


class UnreadOut(Schema):
    count: int
    latest: list[EventOut]


def _form_data(payload: CameraIn, camera: Camera | None) -> dict:
    """Payload -> the POST-like dict CameraForm expects, starting from the camera's current values on update."""
    # a new camera starts from the form's defaults, so the API only needs name and url
    data = {k: f.initial for k, f in CameraForm.base_fields.items() if f.initial is not None}
    if camera is not None:
        z = camera.zone_or_full
        data = {"name": camera.name, "url": camera.url, "username": camera.username,
                "model_id": str(camera.model_id or ""), "classes": [str(c) for c in camera.classes],
                "conf": camera.conf, "imgsz": camera.imgsz, "sample_fps": camera.sample_fps,
                "min_hits": camera.min_hits, "window": camera.window, "cooldown_s": camera.cooldown_s,
                "pre_s": camera.pre_s, "post_s": camera.post_s, "trigger": camera.trigger,
                "motion_method": camera.motion_method, "motion_area_pct": camera.motion_area_pct,
                "motion_still_s": camera.motion_still_s, "motion_require_object": camera.motion_require_object,
                "zone_left": z[0], "zone_top": z[1], "zone_right": z[2], "zone_bottom": z[3]}
    p = payload.dict(exclude_unset=True)
    p.pop("project_id", None)
    zone = p.pop("zone", "unset")
    if zone != "unset":
        z = zone or [0, 0, 1, 1]
        if len(z) != 4:
            raise HttpError(400, "zone must be [left, top, right, bottom] fractions, or null.")
        data.update(zone_left=z[0], zone_top=z[1], zone_right=z[2], zone_bottom=z[3])
    if "classes" in p:
        p["classes"] = [str(c) for c in p["classes"] or []]
    if "model_id" in p:
        p["model_id"] = str(p["model_id"] or "")
    if p.pop("clear_secrets", False):
        data["clear_secrets"] = "on"
    data.update({k: v for k, v in p.items() if v is not None})
    return data


def _validate(request, data, camera=None) -> CameraForm:
    # created without a model: the bundled default (a movement camera may run without one)
    if camera is None and not data.get("model_id") and data.get("trigger") != Camera.MOTION:
        default = MLModel.default_for("detect")
        data["model_id"] = str(default.pk) if default else ""
    form = CameraForm(request.user, data, camera=camera)
    if not form.is_valid():
        raise HttpError(400, "; ".join(f"{k}: {' '.join(v)}" for k, v in form.errors.items()))
    return form


@router.get("/cameras", response=list[CameraOut])
def list_cameras(request, project_id: UUID | None = None):
    qs = cameras_for(request.user).select_related("model")
    return qs.filter(project_id=project_id) if project_id else qs


@router.post("/cameras", response={201: CameraOut})
def create_camera(request, payload: CameraCreateIn):
    project = get_project(request.user, payload.project_id, write=True)
    try:
        check_allowed()
    except CameraRejected as exc:
        raise HttpError(403, str(exc))
    form = _validate(request, _form_data(payload, None))
    return 201, form.save(Camera(project=project, created_by=request.user))


@router.get("/cameras/{uuid:camera_id}", response=CameraOut)
def camera_get(request, camera_id: UUID):
    return get_camera(request.user, camera_id)


@router.patch("/cameras/{uuid:camera_id}", response=CameraOut)
def camera_update(request, camera_id: UUID, payload: CameraIn):
    cam = get_camera(request.user, camera_id, write=True)
    return _validate(request, _form_data(payload, cam), camera=cam).save(cam)


@router.delete("/cameras/{uuid:camera_id}", response={204: None})
def camera_delete(request, camera_id: UUID):
    get_camera(request.user, camera_id, write=True).delete()
    return 204, None


@router.post("/cameras/{uuid:camera_id}/enable", response=CameraOut)
def camera_enable(request, camera_id: UUID):
    try:
        return set_enabled(get_camera(request.user, camera_id, write=True), True)
    except CameraRejected as exc:
        raise HttpError(400, str(exc))


@router.post("/cameras/{uuid:camera_id}/disable", response=CameraOut)
def camera_disable(request, camera_id: UUID):
    return set_enabled(get_camera(request.user, camera_id, write=True), False)


@router.get("/camera-alerts", response=list[EventOut])
def list_alerts(request, project_id: UUID | None = None, camera_id: UUID | None = None, unseen: bool = False,
                limit: int = 100, offset: int = 0):
    qs = events_for(request.user).select_related("camera")
    if project_id:
        qs = qs.filter(project_id=project_id)
    if camera_id:
        qs = qs.filter(camera_id=camera_id)
    if unseen:
        qs = qs.filter(acknowledged_at__isnull=True)
    limit = max(1, min(limit, 1000))
    return qs[offset:offset + limit]


@router.get("/camera-alerts/unseen", response=UnreadOut)
def unseen_alerts(request):
    """For the nav badge: how many alerts nobody has marked as seen, and the newest few."""
    qs = events_for(request.user).filter(acknowledged_at__isnull=True).select_related("camera")
    return {"count": qs.count(), "latest": list(qs[:5])}


@router.get("/camera-alerts/{uuid:event_id}", response=EventOut)
def alert_get(request, event_id: UUID):
    return get_event(request.user, event_id)


@router.post("/camera-alerts/{uuid:event_id}/seen", response=EventOut)
def alert_seen(request, event_id: UUID):
    ev = get_event(request.user, event_id, write=True)
    ev.acknowledged_at, ev.acknowledged_by = timezone.now(), request.user
    ev.save(update_fields=["acknowledged_at", "acknowledged_by"])
    return ev
