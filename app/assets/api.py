from datetime import datetime
from uuid import UUID

from ninja import File, Router, Schema
from ninja.errors import HttpError
from ninja.files import UploadedFile

from projects.access import get_project

from .access import get_asset
from .services import ingest_upload
from .validation import UploadRejected

router = Router()


class AssetOut(Schema):
    id: UUID
    project_id: UUID
    original_name: str
    kind: str
    ext: str
    mime: str
    size_bytes: int
    sha256: str
    width: int | None
    height: int | None
    duration_s: float | None
    fps: float | None
    frame_count: int | None
    metadata: dict
    notes: str
    uploaded_at: datetime


@router.get("/projects/{project_id}/assets", response=list[AssetOut])
def list_assets(request, project_id: UUID, kind: str | None = None):
    qs = get_project(request.user, project_id).assets.all()
    if kind:
        qs = qs.filter(kind=kind)
    return qs


@router.post("/projects/{project_id}/assets", response={201: AssetOut})
def upload_asset(request, project_id: UUID, file: File[UploadedFile]):
    project = get_project(request.user, project_id, write=True)
    try:
        return 201, ingest_upload(project, file, request.user)
    except UploadRejected as exc:
        raise HttpError(400, str(exc))


class FromUrlIn(Schema):
    urls: list[str]
    start: str | None = None  # seconds or m:ss: download only part of each video
    end: str | None = None


class FetchJobOut(Schema):
    id: UUID
    url: str
    status: str


@router.post("/projects/{project_id}/assets/from-url", response={202: list[FetchJobOut]})
def add_from_url(request, project_id: UUID, payload: FromUrlIn):
    """Download videos from links in the background. Poll GET /api/jobs/{id}; when done, result.asset_id is
    the new file."""
    from jobs.services import JobRejected, create_fetch_jobs

    project = get_project(request.user, project_id, write=True)
    try:
        jobs = create_fetch_jobs(request.user, project, payload.urls, payload.start, payload.end)
    except JobRejected as exc:
        raise HttpError(400, str(exc))
    return 202, [{"id": j.pk, "url": j.params["url"], "status": j.status} for j in jobs]


@router.get("/assets/{asset_id}", response=AssetOut)
def asset_detail(request, asset_id: UUID):
    return get_asset(request.user, asset_id)
