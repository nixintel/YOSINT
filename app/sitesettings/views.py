from django.contrib import messages
from django.contrib.admin.views.decorators import staff_member_required
from django.shortcuts import redirect, render
from pydantic import ValidationError

from .forms import SiteSettingsForm
from .models import SiteSettings


def _sections():
    """section name -> (form parser, fields not stored as defaults, label)."""
    from jobs.forms import (detect_params_from_post, keyframe_params_from_post, panorama_params_from_post,
                            timeline_params_from_post)

    return {
        "detect": (detect_params_from_post, {"classes"}, "Detection"),
        "timeline": (timeline_params_from_post, set(), "Timeline"),
        "keyframes": (keyframe_params_from_post, {"classes"}, "Keyframe"),
        "panorama": (panorama_params_from_post,
                     {"source", "keyframe_job_id", "keyframes", "start_s", "end_s", "mask_classes"}, "Panorama"),
    }


def _context():
    from jobs.schemas import (IMGSZ_MAX, IMGSZ_MIN, IMGSZ_STEP, WARP_CHOICES, detect_defaults, keyframe_defaults,
                              panorama_defaults, timeline_defaults)
    from jobs.services import DETECT_TASKS
    from mlmodels.models import MLModel

    models = list(MLModel.objects.filter(status=MLModel.READY, scope=MLModel.GLOBAL, task__in=DETECT_TASKS))

    def pick(model_id):
        m = next((m for m in models if m.pk == model_id), None) or MLModel.default_for("detect")
        return str(m.pk) if m else ""

    defaults, kf, pano = detect_defaults(), keyframe_defaults(), panorama_defaults()
    return {"defaults": defaults, "kf": kf, "tl_params": timeline_defaults(), "detect_models": models,
            "imgsz_range": (IMGSZ_MIN, IMGSZ_MAX, IMGSZ_STEP),
            "default_model_id": pick(defaults.model_id), "kf_model_id": pick(kf.model_id),
            "pano": pano, "pano_model_id": pick(pano.model_id), "warp_choices": WARP_CHOICES}


@staff_member_required
def edit(request):
    obj = SiteSettings.load()
    form = SiteSettingsForm(instance=obj)
    if request.method == "POST":
        if "reset" in request.POST:
            SiteSettings.objects.filter(pk=1).delete()
            SiteSettings.load()
            messages.success(request, "Settings reset to factory defaults.")
            return redirect("sitesettings:edit")
        section = request.POST.get("section")
        sections = _sections()
        if section in sections:
            from jobs.schemas import errors_text

            parse, exclude, label = sections[section]
            try:
                params = parse(request.POST)
            except ValidationError as exc:
                messages.error(request, f"Invalid {label.lower()} defaults: {errors_text(exc)}")
                return redirect("sitesettings:edit")
            obj.job_defaults = {**(obj.job_defaults or {}), section: params.model_dump(mode="json", exclude=exclude)}
            obj.save(update_fields=["job_defaults", "updated_at"])
            messages.success(request, f"{label} defaults saved. They apply to new runs.")
            return redirect("sitesettings:edit")
        form = SiteSettingsForm(request.POST, instance=obj)
        if form.is_valid():
            form.save()
            messages.success(request, "Settings saved.")
            return redirect("sitesettings:edit")
    return render(request, "sitesettings/form.html", {"form": form, **_context()})
