from django.core.exceptions import PermissionDenied
from django.shortcuts import get_object_or_404

from projects.access import projects_for

from .models import Job


def get_job(user, pk, write: bool = False) -> Job:
    job = get_object_or_404(
        Job.objects.select_related("project", "asset", "model").filter(project__in=projects_for(user)), pk=pk
    )
    if write and not job.project.can_edit(user):
        raise PermissionDenied("You have read-only access to this project.")
    return job
