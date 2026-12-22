from django.contrib import messages
from django.contrib.auth.decorators import login_required
from django.core.exceptions import PermissionDenied
from django.shortcuts import get_object_or_404, redirect, render
from django.urls import reverse
from django.views.decorators.http import require_POST

from assets.forms import UploadForm
from sitesettings.models import SiteSettings

from .access import get_project, projects_for
from .forms import AddMemberForm, ProjectForm
from .models import ProjectMember


@login_required
def project_list(request):
    projects = projects_for(request.user).select_related("owner")
    return render(request, "projects/list.html", {"projects": projects})


@login_required
def project_create(request):
    form = ProjectForm(request.POST or None)
    if request.method == "POST" and form.is_valid():
        project = form.save(commit=False)
        project.owner = request.user
        project.save()
        return redirect("projects:detail", pk=project.pk)
    return render(request, "projects/form.html", {"form": form, "title": "New project"})


@login_required
def project_edit(request, pk):
    project = get_project(request.user, pk, write=True)
    form = ProjectForm(request.POST or None, instance=project)
    if request.method == "POST" and form.is_valid():
        form.save()
        return redirect("projects:detail", pk=project.pk)
    return render(request, "projects/form.html", {"form": form, "title": "Edit project", "project": project})


@login_required
def project_detail(request, pk):
    project = get_project(request.user, pk)
    site = SiteSettings.load()
    from jobs.models import Job

    from .models import clean_tag_name
    from .tagging import tag_counts

    kind = request.GET.get("kind")
    tag = clean_tag_name(request.GET.get("tag", ""))
    assets = project.assets.prefetch_related("tags")
    if kind in ("image", "video"):
        assets = assets.filter(kind=kind)
    if tag:
        assets = assets.filter(tags__name__iexact=tag)
    tags = tag_counts(project)
    from cameras.views import project_cameras

    cameras = list(project_cameras(project))
    return render(
        request,
        "projects/detail.html",
        {
            "project": project,
            "assets": assets,
            "has_images": project.assets.filter(kind="image").exists(),
            "kind": kind,
            "can_edit": project.can_edit(request.user),
            "is_owner": project.owner_id == request.user.id,
            "upload_form": UploadForm(),
            "accept": site.accept_attr,
            "site": site,
            "member_form": AddMemberForm(),
            "members": project.members.select_related("user"),
            "jobs": project.jobs.exclude(type__in=Job.NOT_ANALYSIS).select_related("asset")[:10],
            "fetches": project.jobs.filter(type=Job.FETCH).select_related("created_by")[:8],
            "exports": project.jobs.filter(type=Job.EXPORT).select_related("created_by")[:10],
            "tag": tag,
            "tags": tags,
            "asset_tags": [t for t in tags if t["assets"]],
            "cameras": cameras,
            "camera_unread": sum(c.unread for c in cameras),
        },
    )


@login_required
@require_POST
def project_delete(request, pk):
    project = get_project(request.user, pk)
    if project.owner_id != request.user.id:
        raise PermissionDenied
    project.delete()
    messages.success(request, f"Deleted project '{project.name}'.")
    return redirect("projects:list")


@login_required
@require_POST
def member_add(request, pk):
    project = get_project(request.user, pk)
    if project.owner_id != request.user.id:
        raise PermissionDenied
    form = AddMemberForm(request.POST)
    if form.is_valid():
        user = form.cleaned_data["username"]
        if user.id == project.owner_id:
            messages.error(request, "The owner is already in the project.")
        else:
            ProjectMember.objects.update_or_create(project=project, user=user, defaults={"role": form.cleaned_data["role"]})
            messages.success(request, f"{user.username} added as {form.cleaned_data['role']}.")
    else:
        messages.error(request, "; ".join(e for errs in form.errors.values() for e in errs))
    return redirect("projects:detail", pk=project.pk)


@login_required
@require_POST
def member_remove(request, pk, member_id):
    project = get_project(request.user, pk)
    if project.owner_id != request.user.id:
        raise PermissionDenied
    get_object_or_404(ProjectMember, pk=member_id, project=project).delete()
    return redirect("projects:detail", pk=project.pk)


# ---------------------------------------------------------------- tags and notes

def _json_or_back(request, project, payload, status=200):
    from django.http import JsonResponse

    if request.headers.get("Accept", "").startswith("application/json") or request.headers.get("X-Requested-With"):
        return JsonResponse(payload, status=status)
    if status >= 400:
        messages.error(request, payload.get("error", "Could not save."))
    from django.utils.http import url_has_allowed_host_and_scheme

    for target in (request.POST.get("next"), request.META.get("HTTP_REFERER")):
        if target and url_has_allowed_host_and_scheme(target, {request.get_host()}, request.is_secure()):
            return redirect(target)
    return redirect("projects:detail", pk=project.pk)


@login_required
@require_POST
def tags_apply(request, pk):
    """Add/remove tags on one or more objects. POST kind, id (repeated), add, remove (comma-separated)."""
    from .tagging import TagError, apply_tags

    project = get_project(request.user, pk, write=True)
    try:
        items = apply_tags(project, request.POST.get("kind", ""), request.POST.getlist("id"),
                           add=request.POST.getlist("add"), remove=request.POST.getlist("remove"))
    except TagError as exc:
        return _json_or_back(request, project, {"error": str(exc)}, status=400)
    return _json_or_back(request, project, {"items": items,
                                            "project_tags": list(project.tags.values_list("name", flat=True))})


@login_required
@require_POST
def notes_save(request, pk):
    from .tagging import TagError, set_notes

    project = get_project(request.user, pk, write=True)
    try:
        set_notes(project, request.POST.get("kind", ""), request.POST.get("id", ""), request.POST.get("notes", ""))
    except TagError as exc:
        return _json_or_back(request, project, {"error": str(exc)}, status=400)
    if not request.headers.get("X-Requested-With"):
        messages.success(request, "Notes saved.")
    return _json_or_back(request, project, {"ok": True})


@login_required
@require_POST
def tag_rename(request, pk, tag_id):
    from .tagging import TagError, rename_tag

    project = get_project(request.user, pk, write=True)
    try:
        tag = rename_tag(project, tag_id, request.POST.get("name", ""))
        messages.success(request, f"Tag is now called '{tag.name}'.")
    except TagError as exc:
        messages.error(request, str(exc))
    return redirect(reverse("projects:detail", args=[project.pk]) + "#tags")


@login_required
@require_POST
def tag_delete(request, pk, tag_id):
    project = get_project(request.user, pk, write=True)
    tag = get_object_or_404(project.tags, pk=tag_id)
    tag.delete()
    messages.success(request, f"Deleted the tag '{tag.name}' (the tagged items are unchanged).")
    return redirect(reverse("projects:detail", args=[project.pk]) + "#tags")


@login_required
@require_POST
def export_create(request, pk):
    from pydantic import ValidationError

    from jobs.schemas import ExportParams, errors_text
    from jobs.services import JobRejected, create_export_job

    project = get_project(request.user, pk)
    try:
        params = ExportParams(**{k: request.POST.get(k) == "on" for k in
                                 ("include_originals", "include_runs", "include_media", "include_labels")},
                              tag=request.POST.get("tag", ""))
        job = create_export_job(request.user, project, params)
    except ValidationError as exc:
        messages.error(request, f"Invalid export settings: {errors_text(exc)}")
    except JobRejected as exc:
        messages.error(request, str(exc))
    else:
        return redirect("jobs:detail", pk=job.pk)
    return redirect(reverse("projects:detail", args=[project.pk]) + "#export")


@login_required
def search_view(request):
    from jobs.models import Detection

    from .models import Tag
    from .search import SearchQuery, search

    s = SearchQuery.from_params(request.GET)
    projects = list(projects_for(request.user).order_by("name"))
    sections = [] if s.empty else search(request.user, s)
    return render(request, "projects/search.html", {
        "s": s, "sections": sections, "projects": projects,
        "tag_names": sorted({n for n in Tag.objects.filter(project__in=projects).values_list("name", flat=True)},
                            key=str.lower),
        "class_names": list(Detection.objects.filter(job__project__in=projects).order_by("class_name")
                            .values_list("class_name", flat=True).distinct()[:300]),
        "n_results": sum(sec.total for sec in sections),
    })
