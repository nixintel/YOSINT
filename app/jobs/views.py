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
from .forms import (detect_params_from_post, keyframe_params_from_post, panorama_params_from_post,
                    timeline_params_from_post)
from .models import Crop, Job
from .schemas import TimelineParams, errors_text
from .services import JobRejected, cancel_job, create_detect_job, create_keyframe_job, create_panorama_job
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
@require_POST
def keyframes_create(request, asset_pk):
    asset = get_asset(request.user, asset_pk, write=True)
    back = reverse("assets:detail", args=[asset.pk]) + "?tab=keyframes"
    try:
        params = keyframe_params_from_post(request.POST)
        job = create_keyframe_job(request.user, asset, params)
    except ValidationError as exc:
        messages.error(request, f"Invalid keyframe settings: {errors_text(exc)}")
        return redirect(back)
    except JobRejected as exc:
        messages.error(request, str(exc))
        return redirect(back)
    return redirect("jobs:detail", pk=job.pk)


@login_required
def job_detail(request, pk):
    job = get_job(request.user, pk)
    if job.type == Job.PANORAMA:
        return panorama_detail(request, job)
    if job.type == Job.KEYFRAMES:
        return keyframes_detail(request, job)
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


def keyframes_detail(request, job):
    kfs = job.keyframes.all()
    cls = request.GET.get("class")
    if cls:
        kfs = kfs.filter(classes__contains=[cls])
    page = Paginator(kfs, 48).get_page(request.GET.get("page"))
    groups, singles = [], []
    if job.result.get("n_groups"):
        for g in job.crop_groups.select_related("cover").prefetch_related("crops__keyframe"):
            crops = sorted(g.crops.all(), key=lambda c: c.keyframe.t_s)
            if g.size > 1:
                groups.append({"g": g, "crops": crops[:24]})
            else:
                singles.extend(crops)  # objects with no look-alike: shown together, not as 1-item groups
        singles.sort(key=lambda c: (c.class_name, c.keyframe.t_s))
    loose_crops = []
    if not job.result.get("n_groups"):
        loose_crops = list(job.crops.exclude(image="").select_related("keyframe")
                           .order_by("class_name", "-conf")[:300])
    return render(request, "jobs/detail_keyframes.html", {
        "job": job, "page": page, "cls": cls, "can_edit": job.project.can_edit(request.user),
        "params_json": json.dumps(job.params, indent=2), "groups": groups, "singles": singles,
        "loose_crops": loose_crops,
        "show_annotated": request.GET.get("view", "annotated") != "clean",
        "can_stitch": job.project.can_edit(request.user) and job.status == Job.DONE and job.result.get("n_keyframes", 0) >= 2,
    })


_FILE_RE = re.compile(r"^(keyframes/kf\d{4}(_annotated)?|crops/kf\d{4}_\d{2}|panorama|frames/f\d{3})\.jpg$")


@login_required
def job_file(request, pk, path):
    job = get_job(request.user, pk)
    if not _FILE_RE.match(path):
        raise Http404
    full = job.output_dir / path
    if not full.is_file():
        raise Http404
    download = Path(path).name if request.GET.get("download") else None
    resp = serve_file(request, full, content_type="image/jpeg", download_name=download)
    resp["Cache-Control"] = "private, max-age=3600"
    return resp


@login_required
def crop_similar(request, crop_id):
    """Visually similar crops across the whole project (pgvector cosine distance)."""
    from django.shortcuts import get_object_or_404
    from pgvector.django import CosineDistance

    from projects.access import projects_for

    crop = get_object_or_404(Crop.objects.select_related("job", "keyframe", "job__asset")
                             .filter(job__project__in=projects_for(request.user)), pk=crop_id)
    if crop.embedding is None:
        messages.error(request, "This crop has no appearance data. Run keyframes with 'group similar objects' on.")
        return redirect("jobs:detail", pk=crop.job_id)
    similar = (Crop.objects.filter(job__project=crop.job.project).exclude(pk=crop.pk).exclude(embedding=None)
               .select_related("keyframe", "job__asset")
               .annotate(distance=CosineDistance("embedding", crop.embedding)).order_by("distance")[:36])
    same_class = request.GET.get("all") != "1"
    if same_class:
        similar = [c for c in similar if c.class_name == crop.class_name]
    return render(request, "jobs/similar.html", {"crop": crop, "similar": similar, "same_class": same_class})


@login_required
def keyframes_zip(request, pk):
    """Keyframes, crops (in group folders) and a manifest, as one ZIP."""
    import tempfile
    import zipfile

    job = get_job(request.user, pk)
    if job.type != Job.KEYFRAMES or job.status != Job.DONE:
        raise Http404
    stem = f"{Path(job.asset.original_name).stem}_keyframes"
    tmp = tempfile.NamedTemporaryFile(suffix=".zip", delete=False)
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED) as z:  # JPEGs don't compress further
        manifest = {"job_id": str(job.pk), "asset": job.asset.original_name, "asset_sha256": job.asset.sha256,
                    "model": job.model_snapshot, "params": job.params, "device": job.device,
                    "summary": job.result, "keyframes": []}
        for kf in job.keyframes.prefetch_related("crops__group"):
            for rel in filter(None, [kf.image, kf.annotated]):
                f = job.output_dir / rel
                if f.is_file():
                    z.write(f, rel)
            entry = {"number": kf.number, "t_s": kf.t_s, "frame_idx": kf.frame_idx, "image": kf.image,
                     "annotated": kf.annotated or None, "notes": kf.notes, "objects": []}
            for c in kf.crops.all():
                arc = None
                if c.image and (job.output_dir / c.image).is_file():
                    folder = f"crops/group_{c.group.number:03d}_{c.class_name}" if c.group else f"crops/{c.class_name}"
                    arc = f"{folder}/{Path(c.image).name}".replace(" ", "_")
                    z.write(job.output_dir / c.image, arc)
                entry["objects"].append({"class": c.class_name, "conf": c.conf, "bbox": c.bbox, "crop": arc,
                                         "group": c.group.number if c.group else None})
            manifest["keyframes"].append(entry)
        z.writestr("manifest.json", json.dumps(manifest, indent=1, default=str))
    tmp.close()
    resp = serve_file(request, Path(tmp.name), content_type="application/zip", download_name=f"{stem}.zip")
    Path(tmp.name).unlink(missing_ok=True)  # the open file handle keeps the data readable (POSIX)
    return resp


@login_required
@require_POST
def panorama_create(request, asset_pk):
    asset = get_asset(request.user, asset_pk, write=True)
    back = reverse("assets:detail", args=[asset.pk]) + "?tab=panorama"
    try:
        params = panorama_params_from_post(request.POST)
        job = create_panorama_job(request.user, asset, params)
    except ValidationError as exc:
        messages.error(request, f"Invalid panorama settings: {errors_text(exc)}")
        return redirect(back)
    except JobRejected as exc:
        messages.error(request, str(exc))
        return redirect(back)
    return redirect("jobs:detail", pk=job.pk)


@login_required
@require_POST
def panorama_from_keyframes(request, pk):
    """Stitch the keyframes ticked on a keyframes run's page (global panorama defaults for the rest)."""
    from .schemas import panorama_defaults

    src = get_job(request.user, pk, write=True)
    if src.type != Job.KEYFRAMES or src.status != Job.DONE:
        raise Http404
    try:
        base = panorama_defaults().model_copy(update={"source": "keyframes", "keyframe_job_id": src.pk})
        params = panorama_params_from_post(request.POST, base=base)
        job = create_panorama_job(request.user, src.asset, params)
    except ValidationError as exc:
        messages.error(request, f"Could not stitch: {errors_text(exc)}")
        return redirect("jobs:detail", pk=src.pk)
    except JobRejected as exc:
        messages.error(request, str(exc))
        return redirect("jobs:detail", pk=src.pk)
    return redirect("jobs:detail", pk=job.pk)


FRAME_STATUS = {"used": ("ok", "used"), "no_match": ("warn", "didn't match"), "blurry": ("warn", "too blurry"),
                "skipped": ("", "not needed"), "candidate": ("", "not used")}


def panorama_detail(request, job):
    frames = []
    for f in (job.result or {}).get("frames") or []:
        cls, label = FRAME_STATUS.get(f.get("status"), ("", f.get("status")))
        frames.append({**f, "badge": cls, "label": label, "thumb": f"frames/f{f['n']:03d}.jpg"})
    pano = getattr(job, "panorama", None) if job.status == Job.DONE else None
    src_job = None
    if job.params.get("source") == "keyframes":
        src_job = Job.objects.filter(pk=job.params.get("keyframe_job_id")).first()
    return render(request, "jobs/detail_panorama.html", {
        "job": job, "pano": pano, "frames": frames, "src_job": src_job,
        "can_edit": job.project.can_edit(request.user), "params_json": json.dumps(job.params, indent=2),
        "n_masked": sum(1 for f in frames if f.get("masked_frac")),
    })


@login_required
@require_POST
def panorama_save_asset(request, pk):
    """Add the panorama to the project's files, so it can be analysed like any other image."""
    from django.core.files import File

    from assets.services import ingest_upload
    from assets.validation import UploadRejected

    job = get_job(request.user, pk, write=True)
    pano = getattr(job, "panorama", None)
    if job.type != Job.PANORAMA or pano is None:
        raise Http404
    if pano.saved_asset_id:
        return redirect("assets:detail", pk=pano.saved_asset_id)
    path = job.output_dir / pano.image
    if not path.is_file():
        raise Http404
    n = Job.objects.filter(asset=job.asset, type=Job.PANORAMA, created_at__lte=job.created_at).count()
    name = f"{Path(job.asset.original_name).stem}_panorama_{n}.jpg"
    try:
        with open(path, "rb") as fh:
            asset = ingest_upload(job.project, File(fh, name=name), request.user)
    except UploadRejected as exc:
        messages.error(request, f"Could not add the panorama: {exc}")
        return redirect("jobs:detail", pk=job.pk)
    asset.notes = (f"Panorama stitched from {job.asset.original_name} (sha256 {job.asset.sha256}), "
                   f"run {job.pk}.")
    asset.save(update_fields=["notes"])
    pano.saved_asset = asset
    pano.save(update_fields=["saved_asset"])
    messages.success(request, f"Added {name} to the project. You can now run detection on it.")
    return redirect("assets:detail", pk=asset.pk)
