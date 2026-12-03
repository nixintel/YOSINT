from django.contrib import messages
from django.contrib.auth.decorators import login_required
from django.core.exceptions import PermissionDenied
from django.db.models import Q
from django.shortcuts import get_object_or_404, redirect, render
from django.views.decorators.http import require_POST

from .forms import ModelUploadForm
from .models import MLModel
from .services import ModelRejected, can_upload_models, delete_model, ingest_model


def _listable(user):
    if user.is_staff:
        return MLModel.objects.all()
    return MLModel.objects.filter(Q(scope=MLModel.GLOBAL, status=MLModel.READY) | Q(owner=user))


@login_required
def model_list(request):
    allowed = can_upload_models(request.user)
    form = ModelUploadForm()
    if request.method == "POST":
        if not allowed:
            raise PermissionDenied
        form = ModelUploadForm(request.POST, request.FILES)
        if form.is_valid():
            try:
                m = ingest_model(form.cleaned_data["file"], request.user, form.cleaned_data["name"],
                                 form.cleaned_data["description"], form.cleaned_data.get("scope"))
                messages.success(request, f"Uploaded '{m.name}'. The worker is checking it now.")
                return redirect("mlmodels:list")
            except ModelRejected as exc:
                messages.error(request, str(exc))
    models_qs = _listable(request.user).select_related("owner")
    return render(request, "mlmodels/list.html", {
        "models": models_qs, "form": form, "can_upload": allowed,
        "pending": models_qs.filter(status=MLModel.PENDING).exists(),
    })


@login_required
@require_POST
def model_delete(request, pk):
    m = get_object_or_404(_listable(request.user), pk=pk)
    if m.is_bundled or not (request.user.is_staff or m.owner_id == request.user.id):
        raise PermissionDenied
    delete_model(m)
    messages.success(request, f"Deleted model '{m.name}'.")
    return redirect("mlmodels:list")
