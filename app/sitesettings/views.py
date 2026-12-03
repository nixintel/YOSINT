from django.contrib import messages
from django.contrib.admin.views.decorators import staff_member_required
from django.shortcuts import redirect, render
from pydantic import ValidationError

from .forms import SiteSettingsForm
from .models import SiteSettings


def _detect_context():
    from jobs.schemas import IMGSZ_MAX, IMGSZ_MIN, IMGSZ_STEP, detect_defaults
    from jobs.services import DETECT_TASKS
    from mlmodels.models import MLModel

    defaults = detect_defaults()
    models = list(MLModel.objects.filter(status=MLModel.READY, scope=MLModel.GLOBAL, task__in=DETECT_TASKS))
    default_model = next((m for m in models if m.pk == defaults.model_id), None) or MLModel.default_for("detect")
    return {"defaults": defaults, "detect_models": models, "imgsz_range": (IMGSZ_MIN, IMGSZ_MAX, IMGSZ_STEP),
            "default_model_id": str(default_model.pk) if default_model else ""}


@staff_member_required
def edit(request):
    obj = SiteSettings.load()
    form = SiteSettingsForm(instance=obj)
    if request.method == "POST":
        section = request.POST.get("section")
        if "reset" in request.POST:
            SiteSettings.objects.filter(pk=1).delete()
            SiteSettings.load()
            messages.success(request, "Settings reset to factory defaults.")
            return redirect("sitesettings:edit")
        if section == "timeline":
            from jobs.forms import timeline_params_from_post
            from jobs.schemas import errors_text

            try:
                tparams = timeline_params_from_post(request.POST)
            except ValidationError as exc:
                messages.error(request, f"Invalid timeline defaults: {errors_text(exc)}")
                return redirect("sitesettings:edit")
            obj.job_defaults = {**(obj.job_defaults or {}), "timeline": tparams.model_dump(mode="json")}
            obj.save(update_fields=["job_defaults", "updated_at"])
            messages.success(request, "Timeline defaults saved. They apply to new runs; existing timelines can be rebuilt from their job page.")
            return redirect("sitesettings:edit")
        if section == "detect":
            from jobs.forms import detect_params_from_post
            from jobs.schemas import errors_text

            try:
                params = detect_params_from_post(request.POST)
            except ValidationError as exc:
                messages.error(request, f"Invalid detection defaults: {errors_text(exc)}")
                return redirect("sitesettings:edit")
            obj.job_defaults = {**(obj.job_defaults or {}), "detect": params.model_dump(mode="json", exclude={"classes"})}
            obj.save(update_fields=["job_defaults", "updated_at"])
            messages.success(request, "Detection defaults saved.")
            return redirect("sitesettings:edit")
        form = SiteSettingsForm(request.POST, instance=obj)
        if form.is_valid():
            form.save()
            messages.success(request, "Settings saved.")
            return redirect("sitesettings:edit")
    from jobs.schemas import timeline_defaults

    return render(request, "sitesettings/form.html",
                  {"form": form, "tl_params": timeline_defaults(), **_detect_context()})
