from pathlib import Path

from django.conf import settings
from django.contrib import messages
from django.contrib.auth.decorators import login_required
from django.http import Http404
from django.shortcuts import redirect, render
from django.views.decorators.http import require_POST

from core.files import serve_file
from projects.access import get_project

from .access import get_asset
from .forms import AssetNotesForm
from .services import delete_asset, ingest_upload, limits_from_settings
from .validation import UploadRejected


@login_required
@require_POST
def upload(request, project_pk):
    project = get_project(request.user, project_pk, write=True)
    files = request.FILES.getlist("files")
    if not files:
        messages.error(request, "Choose at least one file.")
        return redirect("projects:detail", pk=project.pk)
    limits = limits_from_settings()
    ok = 0
    for f in files:
        try:
            ingest_upload(project, f, request.user, limits)
            ok += 1
        except UploadRejected as exc:
            messages.error(request, f"{f.name}: {exc}")
    if ok:
        messages.success(request, f"Uploaded {ok} file{'s' if ok != 1 else ''}.")
    return redirect("projects:detail", pk=project.pk)


@login_required
def asset_detail(request, pk):
    asset = get_asset(request.user, pk)
    can_edit = asset.project.can_edit(request.user)
    if request.method == "POST":
        if not can_edit:
            raise Http404
        form = AssetNotesForm(request.POST)
        if form.is_valid():
            asset.notes = form.cleaned_data["notes"]
            asset.save(update_fields=["notes"])
            messages.success(request, "Notes saved.")
            return redirect("assets:detail", pk=asset.pk)
    else:
        form = AssetNotesForm(initial={"notes": asset.notes})
    return render(request, "assets/detail.html", {"asset": asset, "form": form, "can_edit": can_edit})


@login_required
def asset_file(request, pk):
    asset = get_asset(request.user, pk)
    path = Path(settings.MEDIA_ROOT) / asset.file.name
    if not path.is_file():
        raise Http404
    download = asset.original_name if request.GET.get("download") else None
    return serve_file(request, path, content_type=asset.mime, download_name=download)


@login_required
@require_POST
def asset_delete(request, pk):
    asset = get_asset(request.user, pk, write=True)
    project_pk = asset.project_id
    delete_asset(asset)
    messages.success(request, f"Deleted {asset.original_name}.")
    return redirect("projects:detail", pk=project_pk)
