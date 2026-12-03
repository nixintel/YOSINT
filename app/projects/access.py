"""Every lookup of user data goes through here, so one user can never reach another's projects."""

from django.core.exceptions import PermissionDenied
from django.db.models import Q
from django.shortcuts import get_object_or_404

from .models import Project


def projects_for(user):
    if not user.is_authenticated:
        return Project.objects.none()
    return Project.objects.filter(Q(owner=user) | Q(members__user=user)).distinct()


def get_project(user, pk, write: bool = False) -> Project:
    project = get_object_or_404(projects_for(user), pk=pk)
    if write and not project.can_edit(user):
        raise PermissionDenied("You have read-only access to this project.")
    return project
