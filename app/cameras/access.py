"""Every camera and alert lookup goes through here, scoped to the user's projects (see projects/access.py)."""

from django.core.exceptions import PermissionDenied
from django.shortcuts import get_object_or_404

from projects.access import projects_for

from .models import Camera, CameraEvent


def cameras_for(user):
    return Camera.objects.filter(project__in=projects_for(user))


def events_for(user):
    return CameraEvent.objects.filter(project__in=projects_for(user))


def get_camera(user, pk, write: bool = False) -> Camera:
    camera = get_object_or_404(cameras_for(user).select_related("project", "model"), pk=pk)
    if write and not camera.project.can_edit(user):
        raise PermissionDenied("You have read-only access to this project.")
    return camera


def get_event(user, pk, write: bool = False) -> CameraEvent:
    event = get_object_or_404(events_for(user).select_related("camera", "project"), pk=pk)
    if write and not event.project.can_edit(user):
        raise PermissionDenied("You have read-only access to this project.")
    return event
