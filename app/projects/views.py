from django.contrib import messages
from django.contrib.auth.decorators import login_required
from django.core.exceptions import PermissionDenied
from django.shortcuts import get_object_or_404, redirect, render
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
    kind = request.GET.get("kind")
    assets = project.assets.all()
    if kind in ("image", "video"):
        assets = assets.filter(kind=kind)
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
            "jobs": project.jobs.select_related("asset")[:10],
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
