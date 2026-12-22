from datetime import datetime
from typing import Literal
from uuid import UUID

from ninja import Router, Schema
from ninja.errors import HttpError

from jobs.schemas import ExportParams

from .access import get_project, projects_for
from .models import Project

router = Router()


class ProjectIn(Schema):
    name: str
    description: str = ""


class ProjectOut(Schema):
    id: UUID
    name: str
    description: str
    owner: str
    created_at: datetime
    updated_at: datetime

    @staticmethod
    def resolve_owner(obj):
        return obj.owner.username


@router.get("", response=list[ProjectOut])
def list_projects(request):
    return projects_for(request.user).select_related("owner")


@router.post("", response={201: ProjectOut})
def create_project(request, payload: ProjectIn):
    return 201, Project.objects.create(owner=request.user, **payload.dict())


@router.get("/{project_id}", response=ProjectOut)
def get_project_api(request, project_id: UUID):
    return get_project(request.user, project_id)


# ---------------------------------------------------------------- tags, notes, export


class TagOut(Schema):
    id: int
    name: str
    assets: int
    jobs: int
    keyframes: int
    groups: int
    detections: int
    alerts: int = 0
    total: int


class TagApplyIn(Schema):
    kind: Literal["asset", "job", "keyframe", "group", "detection", "event"]
    ids: list[str]
    add: list[str] = []
    remove: list[str] = []


class TagApplyOut(Schema):
    items: dict[str, list[str]]


class NotesIn(Schema):
    kind: Literal["asset", "job", "keyframe", "group", "event"]
    id: str
    notes: str


@router.get("/{project_id}/tags", response=list[TagOut])
def list_tags(request, project_id: UUID):
    from .tagging import tag_counts

    return tag_counts(get_project(request.user, project_id))


@router.post("/{project_id}/tags/apply", response=TagApplyOut)
def apply_tags_api(request, project_id: UUID, payload: TagApplyIn):
    """Add and/or remove tags on up to 1000 objects of one kind. Unknown tags are created."""
    from .tagging import TagError, apply_tags

    project = get_project(request.user, project_id, write=True)
    try:
        return {"items": apply_tags(project, payload.kind, payload.ids, add=payload.add, remove=payload.remove)}
    except TagError as exc:
        raise HttpError(400, str(exc))


@router.post("/{project_id}/notes")
def set_notes_api(request, project_id: UUID, payload: NotesIn):
    from .tagging import TagError, set_notes

    project = get_project(request.user, project_id, write=True)
    try:
        set_notes(project, payload.kind, payload.id, payload.notes)
    except TagError as exc:
        raise HttpError(400, str(exc))
    return {"ok": True}


@router.post("/{project_id}/export", response={201: dict})
def export_api(request, project_id: UUID, payload: ExportParams):
    """Start building an export ZIP; poll GET /api/jobs/{id} and download from the run's page when done."""
    from jobs.services import JobRejected, create_export_job

    project = get_project(request.user, project_id)
    try:
        job = create_export_job(request.user, project, payload)
    except JobRejected as exc:
        raise HttpError(400, str(exc))
    return 201, {"job_id": str(job.pk), "status": job.status}
