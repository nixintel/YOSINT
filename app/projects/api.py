from datetime import datetime
from uuid import UUID

from ninja import Router, Schema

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
