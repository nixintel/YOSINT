import csv
import json
import re
from pathlib import Path

from django.contrib import messages
from django.contrib.auth.decorators import login_required
from django.core.paginator import Paginator
from django.http import Http404, HttpResponse, StreamingHttpResponse
from django.shortcuts import redirect, render
from django.urls import reverse
from django.views.decorators.http import require_POST
from pydantic import ValidationError

from assets.access import get_asset
from core.files import serve_file

from .access import get_job
from .forms import detect_params_from_post, timeline_params_from_post
from .models import Job
from .schemas import TimelineParams, errors_text
from .services import JobRejected, cancel_job, create_detect_job
from .timeline import compute_and_store_timeline, timeline_payload

OUTPUT_KEYS = {"annotated"}


@login_required
@require_POST
def detect_create(request, asset_pk):
    asset = get_asset(request.user, asset_pk, write=True)
    try:
        params = detect_params_from_post(request.POST)
        job = create_detect_job(request.user, asset, params)
    except ValidationError as exc:
        messages.error(request, f"Invalid settings: {errors_text(exc)}")
        return redirect("assets:detail", pk=asset.pk)
    except JobRejected as exc:
        messages.error(request, str(exc))
        return redirect("assets:detail", pk=asset.pk)
    return redirect("jobs:detail", pk=job.pk)


@login_required
def job_detail(request, pk):
    job = get_job(request.user, pk)
    dets = job.detections.all()
    cls = request.GET.get("class")
    if cls:
        dets = dets.filter(class_name=cls)
    page = Paginator(dets, 200).get_page(request.GET.get("page"))
    ctx = {
        "job": job, "page": page, "cls": cls, "can_edit": job.project.can_edit(request.user),
        "params_json": json.dumps(job.params, indent=2),
    }
    tl = (job.result or {}).get("timeline")
    if tl and job.status == Job.DONE:
        ctx["timeline"] = tl
        ctx["tl_params"] = TimelineParams(**tl.get("params", {}))
        ctx["objects_by_class"] = {c["name"]: c.get("objects") for c in tl.get("classes", [])}
        ctx["timeline_data"] = timeline_payload(job, lambda k: reverse("jobs:thumb", args=[job.pk, k]))
    return render(request, "jobs/detail.html", ctx)


@login_required
def job_output(request, pk, key):
    job = get_job(request.user, pk)
    name = (job.result.get("outputs") or {}).get(key)
    if key not in OUTPUT_KEYS or not name:
        raise Http404
    path = job.output_dir / Path(name).name
    if not path.is_file():
        raise Http404
    download = f"{Path(job.asset.original_name).stem}_{key}{path.suffix}" if request.GET.get("download") else None
    return serve_file(request, path, download_name=download)


class _Echo:
    def write(self, value):
        return value


@login_required
def job_export(request, pk, fmt):
    job = get_job(request.user, pk)
    stem = f"{Path(job.asset.original_name).stem}_detections" if job.asset else f"job_{job.pk}"
    fields = ["frame_idx", "t_s", "class_id", "class_name", "conf", "x1", "y1", "x2", "y2", "track_id"]
    qs = job.detections.values_list(*fields)
    if fmt == "csv":
        writer = csv.writer(_Echo())

        def rows():
            yield writer.writerow(fields)
            for r in qs.iterator(chunk_size=5000):
                yield writer.writerow(r)

        resp = StreamingHttpResponse(rows(), content_type="text/csv")
        resp["Content-Disposition"] = f'attachment; filename="{stem}.csv"'
        return resp
    if fmt == "json":
        payload = {
            "job_id": str(job.pk), "asset": job.asset.original_name if job.asset else None,
            "asset_sha256": job.asset.sha256 if job.asset else None, "model": job.model_snapshot,
            "params": job.params, "device": job.device, "summary": job.result,
            "detections": [dict(zip(fields, r)) for r in qs.iterator(chunk_size=5000)],
        }
        resp = HttpResponse(json.dumps(payload, indent=1, default=str), content_type="application/json")
        resp["Content-Disposition"] = f'attachment; filename="{stem}.json"'
        return resp
    raise Http404


@login_required
@require_POST
def job_cancel(request, pk):
    job = get_job(request.user, pk, write=True)
    cancel_job(job)
    return redirect("jobs:detail", pk=job.pk)


@login_required
@require_POST
def job_delete(request, pk):
    job = get_job(request.user, pk, write=True)
    asset_pk = job.asset_id
    if job.is_active:
        cancel_job(job)
        messages.error(request, "The job was still running; it has been cancelled. Delete it once it stops.")
        return redirect("jobs:detail", pk=job.pk)
    job.delete()
    messages.success(request, "Job deleted.")
    return redirect("assets:detail", pk=asset_pk) if asset_pk else redirect("projects:list")


@login_required
@require_POST
def timeline_recompute(request, pk):
    job = get_job(request.user, pk, write=True)
    if job.status != Job.DONE or not (job.asset and job.asset.is_video):
        raise Http404
    try:
        params = timeline_params_from_post(request.POST)
    except ValidationError as exc:
        messages.error(request, f"Invalid timeline settings: {errors_text(exc)}")
        return redirect("jobs:detail", pk=job.pk)
    tl = compute_and_store_timeline(job, params)
    messages.success(request, f"Timeline rebuilt: {tl['n_objects']} objects.")
    return redirect(reverse("jobs:detail", args=[job.pk]) + "#timeline")


_THUMB_RE = re.compile(r"^[tc]\d+$")


@login_required
def job_thumb(request, pk, key):
    job = get_job(request.user, pk)
    if not _THUMB_RE.match(key) or key not in ((job.result or {}).get("thumbs") or {}):
        raise Http404
    path = job.output_dir / "thumbs" / f"{key}.jpg"
    if not path.is_file():
        raise Http404
    resp = serve_file(request, path, content_type="image/jpeg")
    resp["Cache-Control"] = "private, max-age=3600"
    return resp


@login_required
def timeline_export(request, pk, fmt):
    job = get_job(request.user, pk)
    tl = (job.result or {}).get("timeline")
    if not tl:
        raise Http404
    stem = f"{Path(job.asset.original_name).stem}_timeline"
    objs = list(job.tracked_objects.all())
    if fmt == "csv":
        resp = HttpResponse(content_type="text/csv")
        resp["Content-Disposition"] = f'attachment; filename="{stem}.csv"'
        w = csv.writer(resp)
        w.writerow(["object_id", "class", "start_s", "end_s", "visible_s", "max_conf", "detections",
                    "raw_track_ids", "segments"])
        for o in objs:
            w.writerow([o.object_id, o.class_name, o.start_t, o.end_t, o.duration_s, o.max_conf, o.n_detections,
                        " ".join(map(str, o.raw_track_ids)),
                        " ".join(f"{s:.2f}-{e:.2f}" for s, e in o.segments)])
        return resp
    if fmt == "json":
        payload = {
            "job_id": str(job.pk), "asset": job.asset.original_name, "asset_sha256": job.asset.sha256,
            "model": job.model_snapshot, "detect_params": job.params, "timeline_params": tl.get("params"),
            "duration_s": tl.get("duration_s"), "classes": tl.get("classes"), "counts_per_second": tl.get("counts"),
            "objects": [{"object_id": o.object_id, "class": o.class_name, "start_s": o.start_t, "end_s": o.end_t,
                         "visible_s": o.duration_s, "segments": o.segments, "max_conf": o.max_conf,
                         "detections": o.n_detections, "raw_track_ids": o.raw_track_ids, "best": o.best}
                        for o in objs],
        }
        resp = HttpResponse(json.dumps(payload, indent=1), content_type="application/json")
        resp["Content-Disposition"] = f'attachment; filename="{stem}.json"'
        return resp
    raise Http404
