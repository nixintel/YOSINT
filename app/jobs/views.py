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

OUTPUT_KEYS = {"annotated", "view", "export"}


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
    if job.type == Job.SATELLITE:
        return satellite_detail(request, job)
    if job.type == Job.KEYFRAMES:
        return keyframes_detail(request, job)
    if job.type == Job.FETCH:
        from assets.models import MediaAsset

        aid = (job.result or {}).get("asset_id")
        return render(request, "jobs/detail_fetch.html", {
            "job": job, "can_edit": job.project.can_edit(request.user),
            "asset": MediaAsset.objects.filter(pk=aid, project=job.project).first() if aid else None})
    if job.type == Job.EXPORT:
        return render(request, "jobs/detail_export.html", {
            "job": job, "can_edit": job.project.can_edit(request.user),
            "params_json": json.dumps(job.params, indent=2)})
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
        # keyframes pinned on the timeline: this run's own (combined run), else the latest keyframes run
        kf_job = job if job.result.get("n_keyframes") else (
            Job.objects.filter(asset=job.asset, type=Job.KEYFRAMES, status=Job.DONE).order_by("-finished_at").first())
        if kf_job:
            ctx["kf_job"] = kf_job
            ctx["timeline_data"]["keyframes"] = [
                {"n": k.number, "t": k.t_s, "classes": k.classes,
                 "thumb": reverse("jobs:file", args=[kf_job.pk, k.annotated or k.image])}
                for k in kf_job.keyframes.all()[:2000]]
    if job.status == Job.DONE:
        ctx.update(keyframes_context(request, job))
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
    if job.type == Job.EXPORT:  # always a download, dated so several exports don't overwrite each other
        return serve_file(request, path, content_type="application/zip",
                          download_name=f"{path.stem}_{job.created_at:%Y%m%d-%H%M}.zip")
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
    if job.type == Job.SATELLITE:
        fields = ["id", "class_id", "class_name", "conf", "x1", "y1", "x2", "y2", "angle", "polygon", "length_m",
                  "width_m", "lon", "lat", "geo_polygon"]
    qs = job.detections.values_list(*fields)
    if fmt == "csv":
        writer = csv.writer(_Echo())

        def flat(r):  # polygons as "x y;x y;..." so the CSV stays one value per cell
            return [";".join(f"{p[0]} {p[1]}" for p in v) if isinstance(v, list) else v for v in r]

        def rows():
            yield writer.writerow(fields)
            for r in qs.iterator(chunk_size=5000):
                yield writer.writerow(flat(r))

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
    messages.success(request, {Job.EXPORT: "Export deleted.", Job.FETCH: "Download removed from the list."}
                     .get(job.type, "Job deleted."))
    return redirect("assets:detail", pk=asset_pk) if asset_pk else redirect("projects:detail", pk=job.project_id)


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
        from .timeline import TIMELINE_CSV_HEADER, timeline_csv_row

        w = csv.writer(resp)
        w.writerow(TIMELINE_CSV_HEADER)
        for o in objs:
            w.writerow(timeline_csv_row(o))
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
    return render(request, "jobs/detail_keyframes.html", {
        "job": job, "can_edit": job.project.can_edit(request.user),
        "params_json": json.dumps(job.params, indent=2), **keyframes_context(request, job),
    })


def keyframes_context(request, job) -> dict:
    """The keyframe gallery and look-alike groups of a run (fast keyframes, or a combined detection run).
    Query parameters are kf_class / kf_page / kf_view so they don't clash with the detections table."""
    if not (job.result or {}).get("n_keyframes") and job.type != Job.KEYFRAMES:
        return {}
    kfs = job.keyframes.prefetch_related("tags")
    cls = request.GET.get("kf_class")
    if cls:
        kfs = kfs.filter(classes__contains=[cls])
    page = Paginator(kfs, 48).get_page(request.GET.get("kf_page"))
    groups, singles = [], []
    if job.result.get("n_groups"):
        for g in job.crop_groups.select_related("cover").prefetch_related("crops__keyframe", "tags"):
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
    return {
        "kf_page": page, "kf_cls": cls, "groups": groups, "singles": singles, "loose_crops": loose_crops,
        "show_annotated": request.GET.get("kf_view", "annotated") != "clean",
        "can_stitch": job.project.can_edit(request.user) and job.status == Job.DONE and job.result.get("n_keyframes", 0) >= 2,
    }


_FILE_RE = re.compile(r"^(keyframes/kf\d{4}(_annotated)?|crops/kf\d{4}_\d{2}|crops/d\d+|panorama|frames/f\d{3})\.jpg$")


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
    if job.status != Job.DONE or not (job.result or {}).get("n_keyframes"):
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
    if src.status != Job.DONE or not (src.result or {}).get("n_keyframes"):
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


# ---------------------------------------------------------------- satellite / large image

@login_required
@require_POST
def satellite_create(request, asset_pk):
    from .forms import satellite_params_from_post
    from .services import create_satellite_jobs

    asset = get_asset(request.user, asset_pk, write=True)
    back = reverse("assets:detail", args=[asset.pk]) + "?tab=satellite"
    try:
        params = satellite_params_from_post(request.POST)
        jobs = create_satellite_jobs(request.user, [asset], params)
    except ValidationError as exc:
        messages.error(request, f"Invalid settings: {errors_text(exc)}")
        return redirect(back)
    except JobRejected as exc:
        messages.error(request, str(exc))
        return redirect(back)
    return redirect("jobs:detail", pk=jobs[0].pk)


@login_required
def satellite_batch(request, project_pk):
    """Same settings on several images of a project (ticked on the project page, or "run all again")."""
    from assets.models import MediaAsset
    from assets.views import analysis_context
    from projects.access import get_project
    from sitesettings.models import SiteSettings

    from .forms import satellite_params_from_post
    from .schemas import SatelliteParams
    from .services import create_satellite_jobs

    project = get_project(request.user, project_pk, write=True)
    ids = request.POST.getlist("asset") if request.method == "POST" else request.GET.getlist("asset")
    assets = list(MediaAsset.objects.filter(project=project, kind=MediaAsset.IMAGE, pk__in=_uuids(ids))
                  .order_by("original_name"))
    if not assets:
        messages.error(request, "Tick one or more images first.")
        return redirect("projects:detail", pk=project.pk)
    limit = SiteSettings.load().max_satellite_images
    if request.method == "POST":
        try:
            params = satellite_params_from_post(request.POST)
            jobs = create_satellite_jobs(request.user, assets, params)
        except ValidationError as exc:
            messages.error(request, f"Invalid settings: {errors_text(exc)}")
        except JobRejected as exc:
            messages.error(request, str(exc))
        else:
            if len(jobs) == 1:
                return redirect("jobs:detail", pk=jobs[0].pk)
            return redirect("jobs:batch", batch=jobs[0].batch)
    ctx = analysis_context(request.user, assets[0])
    # "Run all again with changes": start from an earlier run's settings
    src = Job.objects.filter(pk__in=_uuids([request.GET.get("from", "")]), project=project,
                             type=Job.SATELLITE).first()
    if src:
        try:
            sat = SatelliteParams(**src.params)
        except ValidationError:
            sat = None
        if sat:
            ctx.update(sat=sat, prefilled="satellite",
                       sat_model_id=str(sat.model_id) if any(m.pk == sat.model_id for m in ctx["sat_models"])
                       else ctx["sat_model_id"])
    total_px = sum((a.width or 0) * (a.height or 0) for a in assets)
    return render(request, "jobs/satellite_batch.html", {
        **ctx, "project": project, "assets": assets, "limit": limit, "too_many": len(assets) > limit,
        "total_mp": round(total_px / 1e6, 1), "n_geo": sum(1 for a in assets if a.geo), "src_job": src,
    })


@login_required
def satellite_batch_detail(request, batch):
    """All runs of one batch side by side, with live status and "run all again with changes"."""
    from projects.access import projects_for

    jobs = list(Job.objects.filter(batch=batch, project__in=projects_for(request.user))
                .select_related("asset", "project", "created_by").order_by("asset__original_name"))
    if not jobs:
        raise Http404
    first = jobs[0]
    totals: dict[str, int] = {}
    for j in jobs:
        for c in (j.result or {}).get("classes", []) if j.status == Job.DONE else []:
            totals[c["class_name"]] = totals.get(c["class_name"], 0) + c["detections"]
    rerun = reverse("jobs:satellite-batch", args=[first.project_id]) + "?" + "&".join(
        f"asset={j.asset_id}" for j in jobs) + f"&from={first.pk}"
    return render(request, "jobs/batch_satellite.html", {
        "jobs": jobs, "first": first, "project": first.project, "can_edit": first.project.can_edit(request.user),
        "totals": sorted(totals.items(), key=lambda kv: -kv[1]), "rerun_url": rerun,
        "n_crops": sum((j.result or {}).get("crops") or 0 for j in jobs if j.status == Job.DONE),
        "n_done": sum(1 for j in jobs if j.status == Job.DONE), "any_active": any(j.is_active for j in jobs),
        "class_names": [(first.model.class_names if first.model else {}).get(str(c), str(c))
                        for c in first.params.get("classes") or []],
        "params_json": json.dumps(first.params, indent=2),
    })


SAT_DETECTION_PAGE = 100


def satellite_detail(request, job):
    dets = job.detections.prefetch_related("tags").order_by("-conf")
    cls = request.GET.get("class")
    if cls:
        dets = dets.filter(class_name=cls)
    page = Paginator(dets, SAT_DETECTION_PAGE).get_page(request.GET.get("page"))
    from vision.cropbox import crop_rel

    for d in page.object_list:
        d.len_px, d.wid_px = _poly_sides(d.polygon)
        d.crop = crop_rel(d.pk)
    r = job.result or {}
    has_crops = bool(r.get("crops"))
    view = "cutouts" if has_crops and request.GET.get("view") == "cutouts" else "table"
    overlay = []
    if job.status == Job.DONE:
        for d in job.detections.all().values("id", "class_id", "class_name", "conf", "polygon", "length_m",
                                             "width_m", "lon", "lat"):
            overlay.append({"id": d["id"], "c": d["class_id"], "n": d["class_name"], "p": d["conf"],
                            "poly": d["polygon"], "l": d["length_m"], "w": d["width_m"]})
    return render(request, "jobs/detail_satellite.html", {
        "job": job, "page": page, "cls": cls, "can_edit": job.project.can_edit(request.user),
        "params_json": json.dumps(job.params, indent=2), "overlay": overlay,
        "has_geo": bool(r.get("geo")), "has_size": bool(r.get("gsd_m")),
        "geo_json": json.dumps(r.get("geo"), indent=2) if r.get("geo") else "",
        "has_crops": has_crops, "view": view,
    })


@login_required
def satellite_geojson(request, pk):
    from vision.geo import geojson

    job = get_job(request.user, pk)
    if job.type != Job.SATELLITE or job.status != Job.DONE or not (job.result or {}).get("geo"):
        raise Http404
    rows = job.detections.exclude(geo_polygon=None).values("id", "class_id", "class_name", "conf", "angle",
                                                           "length_m", "width_m", "lon", "lat", "geo_polygon")
    props = {"job_id": str(job.pk), "asset": job.asset.original_name, "asset_sha256": job.asset.sha256,
             "model": job.model_snapshot.get("name"), "model_sha256": job.model_snapshot.get("sha256"),
             "conf_threshold": job.params.get("conf"), "crs_of_source": job.result["geo"].get("crs")}
    data = geojson(list(rows), props)
    resp = HttpResponse(json.dumps(data), content_type="application/geo+json")
    resp["Content-Disposition"] = f'attachment; filename="{Path(job.asset.original_name).stem}_detections.geojson"'
    return resp


def _uuids(values) -> list:
    import uuid

    out = []
    for v in values:
        try:
            out.append(uuid.UUID(str(v)))
        except ValueError:
            pass
    return out


def _poly_sides(poly) -> tuple[float | None, float | None]:
    """(length, width) in pixels of a 4-corner box."""
    import math

    if not poly or len(poly) != 4:
        return None, None
    s = [math.dist(poly[k], poly[(k + 1) % 4]) for k in range(4)]
    a, b = (s[0] + s[2]) / 2, (s[1] + s[3]) / 2
    return max(a, b), min(a, b)


# ---------------------------------------------------------------- satellite cut-outs (ZIP)

CROP_FIELDS = ["file", "image", "detection_id", "class_name", "conf", "x1", "y1", "x2", "y2", "crop_x0", "crop_y0",
               "crop_x1", "crop_y1", "angle", "length_m", "width_m", "lat", "lon"]


def _add_crops(z, job, prefix: str = "") -> list[dict]:
    """Write a run's cut-outs into an open ZipFile as <prefix><class>/<image>_<rank>_<class>_<conf>.jpg."""
    from vision.cropbox import crop_rel, crop_window, safe_name

    stem = safe_name(Path(job.asset.original_name).stem)
    w, h = (job.result or {}).get("width") or 0, (job.result or {}).get("height") or 0
    rows = []
    for rank, d in enumerate(job.detections.order_by("-conf", "id"), 1):
        src = job.output_dir / crop_rel(d.pk)
        if not src.is_file():
            continue
        cls = safe_name(d.class_name)
        arc = f"{prefix}{cls}/{stem}_{rank:04d}_{cls}_{d.conf:.2f}.jpg"
        z.write(src, arc)
        x0, y0, x1, y1 = crop_window([d.x1, d.y1, d.x2, d.y2], w, h)
        rows.append({"file": arc, "image": job.asset.original_name, "detection_id": d.pk, "class_name": d.class_name,
                     "conf": d.conf, "x1": d.x1, "y1": d.y1, "x2": d.x2, "y2": d.y2, "crop_x0": x0, "crop_y0": y0,
                     "crop_x1": x1, "crop_y1": y1, "angle": d.angle, "length_m": d.length_m, "width_m": d.width_m,
                     "lat": d.lat, "lon": d.lon})
    return rows


def _crops_zip_response(request, jobs, name: str, per_image: bool = False):
    import io
    import tempfile
    import zipfile

    tmp = tempfile.NamedTemporaryFile(suffix=".zip", delete=False)
    multi = per_image or len(jobs) > 1
    manifest = {"note": "Cut-outs of detected objects, from the full-resolution originals. Each file's crop_* "
                        "window is in the original image's pixels; x1..y2 is the object's upright box.",
                "runs": [], "cutouts": []}
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED) as z:  # JPEGs don't compress further
        for job in jobs:
            prefix = f"{safe_dir(job.asset.original_name)}/" if multi else ""
            manifest["cutouts"] += _add_crops(z, job, prefix)
            manifest["runs"].append({"job_id": str(job.pk), "image": job.asset.original_name,
                                     "image_sha256": job.asset.sha256, "model": job.model_snapshot,
                                     "params": job.params, "device": job.device,
                                     "georeferenced": bool((job.result or {}).get("geo"))})
        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=CROP_FIELDS)
        w.writeheader()
        w.writerows(manifest["cutouts"])
        z.writestr("cutouts.csv", buf.getvalue())
        z.writestr("manifest.json", json.dumps(manifest, indent=1, default=str))
    tmp.close()
    resp = serve_file(request, Path(tmp.name), content_type="application/zip", download_name=name)
    Path(tmp.name).unlink(missing_ok=True)
    return resp


def safe_dir(name: str) -> str:
    from vision.cropbox import safe_name

    return safe_name(Path(name).stem)


@login_required
def satellite_crops_zip(request, pk):
    job = get_job(request.user, pk)
    if job.type != Job.SATELLITE or job.status != Job.DONE or not (job.result or {}).get("crops"):
        raise Http404
    return _crops_zip_response(request, [job], f"{safe_dir(job.asset.original_name)}_cutouts.zip")


@login_required
def batch_crops_zip(request, batch):
    from projects.access import projects_for

    jobs = list(Job.objects.filter(batch=batch, project__in=projects_for(request.user), status=Job.DONE)
                .select_related("asset").order_by("asset__original_name"))
    jobs = [j for j in jobs if (j.result or {}).get("crops")]
    if not jobs:
        raise Http404
    return _crops_zip_response(request, jobs, f"batch_{str(batch)[:8]}_cutouts.zip", per_image=True)
