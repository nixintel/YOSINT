from pathlib import Path

from django.conf import settings
from django.contrib import messages
from django.contrib.auth.decorators import login_required
from django.http import Http404
from django.shortcuts import redirect, render
from django.urls import reverse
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
@require_POST
def upload_url(request, project_pk):
    """Add videos from links: one background download (yt-dlp) per link."""
    from jobs.services import JobRejected, create_fetch_jobs

    project = get_project(request.user, project_pk, write=True)
    urls = request.POST.get("urls", "").splitlines()
    back = redirect(reverse("projects:detail", args=[project.pk]) + "#downloads")
    try:
        jobs = create_fetch_jobs(request.user, project, urls, request.POST.get("start"), request.POST.get("end"))
    except JobRejected as exc:
        messages.error(request, str(exc))
        return back
    n = len(jobs)
    messages.success(request, f"Downloading {n} video{'s' if n != 1 else ''}. {'They appear' if n != 1 else 'It appears'}"
                              " with the other files when ready.")
    return back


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
    return render(request, "assets/detail.html", {
        "asset": asset, "form": form, "can_edit": can_edit,
        **analysis_context(request.user, asset, from_job=request.GET.get("from")),
    })


def _prefill(asset, from_job):
    """Settings of an earlier run on this asset ("run again with changes"), as {type: params}."""
    import uuid

    from pydantic import ValidationError

    from jobs.models import Job
    from jobs.schemas import DetectParams, KeyframeParams, PanoramaParams, SatelliteParams

    try:
        job = Job.objects.filter(pk=uuid.UUID(str(from_job)), asset=asset).first() if from_job else None
    except ValueError:
        return {}
    schema = {Job.DETECT: DetectParams, Job.KEYFRAMES: KeyframeParams, Job.PANORAMA: PanoramaParams,
              Job.SATELLITE: SatelliteParams}.get(
        job.type if job else None)
    if not schema:
        return {}
    try:
        params = schema(**job.params)
    except ValidationError:
        return {}
    if job.type == Job.PANORAMA:  # always offer the video form; keyframe picks don't carry over
        params = params.model_copy(update={"source": "video", "keyframe_job_id": None, "keyframes": []})
    return {job.type: params}


def sat_model_info(m) -> dict:
    """What the satellite form needs to re-tune itself when this model is picked: the size the model was
    trained at (image size and tile size follow it) and a line about what it is good for."""
    n = len(m.class_names or {})
    if m.task == "obb":
        imgsz = 1024
        hint = ("Trained on straight-down aerial and satellite imagery at 1024 px. "
                + ("Knows 15 overhead classes (DOTA): planes, ships, vehicles, storage tanks, sports pitches, "
                   "harbours, bridges and more. " if m.bundled_name == "yolo26n-obb.pt" else f"Knows {n} classes. ")
                + "Rotated boxes fit ships and planes closely and give their length and heading.")
    else:
        imgsz = 640
        hint = (("Trained on ground-level photos (COCO, 80 everyday classes) at 640 px. "
                 "Suits oblique and low drone images; on straight-down satellite imagery it finds little. "
                 if m.bundled_name == "yolo26n.pt" else f"An upright-box model with {n} classes, assumed trained at 640 px. ")
                + "Results are upright boxes, so no heading.")
    return {"imgsz": imgsz, "hint": hint, "name": m.name}


def analysis_context(user, asset, from_job=None) -> dict:
    from core.tasks import load_workers
    from jobs.schemas import (IMGSZ_MAX, IMGSZ_MIN, IMGSZ_STEP, SAT_IMGSZ_MAX, WARP_CHOICES, detect_defaults,
                              detect_keyframe_defaults,
                              keyframe_defaults, panorama_defaults, satellite_defaults)
    from jobs.services import detect_models_for, eta_seconds, satellite_models_for
    from mlmodels.models import MLModel

    models = list(detect_models_for(user))
    prefill = _prefill(asset, from_job)
    defaults = prefill.get("detect") or detect_defaults()
    kf = prefill.get("keyframes") or keyframe_defaults()
    pano = prefill.get("panorama") or panorama_defaults()
    sat = prefill.get("satellite") or satellite_defaults()
    sat_models = satellite_models_for(user) if not asset.is_video else []

    def pick(model_id):
        m = next((m for m in models if m.pk == model_id), None) or MLModel.default_for("detect")
        return str(m.pk) if m else ""

    bench = max((w.get("benchmark_fps_640") or 0 for w in load_workers().values()), default=0) or None
    return {
        "detect_models": models,
        "default_model_id": pick(defaults.model_id),
        "kf": kf,
        "kf_model_id": pick(kf.model_id),
        "pano": pano,
        "pano_model_id": pick(pano.model_id),
        "warp_choices": WARP_CHOICES,
        "prefilled": next(iter(prefill), None),
        "sat": sat,
        "sat_models": sat_models,
        "sat_model_id": next((str(m.pk) for m in sat_models if m.pk == sat.model_id), None)
        or str(getattr(MLModel.default_for("obb"), "pk", "")),
        "sat_imgsz_max": SAT_IMGSZ_MAX,
        "sat_model_info": {str(m.pk): sat_model_info(m) for m in sat_models},
        "max_batch": _max_batch(),
        "model_classes": {str(m.pk): m.class_choices() for m in list(models) + list(sat_models)},
        "defaults": defaults,
        "kfd": defaults.keyframes or detect_keyframe_defaults(),
        "with_keyframes": defaults.keyframes is not None if "detect" in prefill else True,
        "imgsz_range": (IMGSZ_MIN, IMGSZ_MAX, IMGSZ_STEP),
        "bench_fps": bench,
        "eta": eta_seconds(asset, defaults, bench),
        "jobs": asset.jobs.select_related("model", "created_by")[:20],
    }


@login_required
def asset_file(request, pk):
    asset = get_asset(request.user, pk)
    path = Path(settings.MEDIA_ROOT) / asset.file.name
    if not path.is_file():
        raise Http404
    download = asset.original_name if request.GET.get("download") else None
    return serve_file(request, path, content_type=asset.mime, download_name=download)


@login_required
def asset_preview(request, pk):
    asset = get_asset(request.user, pk)
    path = Path(settings.MEDIA_ROOT) / asset.preview_rel
    if not asset.has_preview or not path.is_file():
        raise Http404
    resp = serve_file(request, path, content_type="image/jpeg")
    resp["Cache-Control"] = "private, max-age=3600"
    return resp


@login_required
@require_POST
def asset_delete(request, pk):
    asset = get_asset(request.user, pk, write=True)
    project_pk = asset.project_id
    delete_asset(asset)
    messages.success(request, f"Deleted {asset.original_name}.")
    return redirect("projects:detail", pk=project_pk)


def _max_batch() -> int:
    from sitesettings.models import SiteSettings

    return SiteSettings.load().max_satellite_images
