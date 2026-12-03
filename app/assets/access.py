from django.core.exceptions import PermissionDenied
from django.shortcuts import get_object_or_404

from projects.access import projects_for

from .models import MediaAsset


def get_asset(user, pk, write: bool = False) -> MediaAsset:
    asset = get_object_or_404(
        MediaAsset.objects.select_related("project").filter(project__in=projects_for(user)), pk=pk
    )
    if write and not asset.project.can_edit(user):
        raise PermissionDenied("You have read-only access to this project.")
    return asset
