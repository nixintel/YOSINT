"""Celery tasks: the only place that touches both Django and the vision package."""

import logging
import shutil
from pathlib import Path

from celery import shared_task
from django.conf import settings
from django.utils import timezone

log = logging.getLogger(__name__)
BATCH = 5000


@shared_task(bind=True, name="jobs.run_detect", acks_late=True)
def run_detect(self, job_id: str):
    from vision import detect as vd
    from vision.device import resolve_device

    from .models import Detection, Job

    job = Job.objects.select_related("asset", "model").get(pk=job_id)
    if job.status != Job.QUEUED:
        return  # cancelled before it started, or a duplicate delivery
    device = resolve_device()
    Job.objects.filter(pk=job.pk).update(status=Job.RUNNING, started_at=timezone.now(), device=device,
                                         message="Loading model", progress=0.0)
    asset = job.asset
    src = Path(settings.MEDIA_ROOT) / asset.file.name
    p = job.params
    params = vd.DetectParams(conf=p["conf"], imgsz=p["imgsz"], classes=p.get("classes") or None,
                             vid_stride=p.get("vid_stride", 1), track=p.get("track", True) and asset.is_video,
                             tracker=p.get("tracker", "bytetrack"))

    def progress(frac, msg):
        Job.objects.filter(pk=job.pk, status=Job.RUNNING).update(progress=round(frac, 4), message=msg[:255])

    def cancelled():
        return Job.objects.filter(pk=job.pk, status=Job.CANCELLING).exists()

    shutil.rmtree(job.output_dir, ignore_errors=True)
    kfp = p.get("keyframes") if asset.is_video else None
    selector = None
    if kfp:  # combined run: keyframes picked from the same detection pass
        from vision import keyframes as vk

        selector = vk.KeyframeSelector(
            vk.KeyframeParams(zone=(kfp["zone_left"], kfp["zone_top"], kfp["zone_right"], kfp["zone_bottom"]),
                              cooldown_s=kfp["cooldown_s"], max_keyframes=kfp["max_keyframes"],
                              dedupe_hamming=kfp["dedupe_hamming"], save_annotated=kfp["save_annotated"],
                              save_crops=kfp["save_crops"], crop_padding=kfp["crop_padding"]),
            (asset.width or 0, asset.height or 0), job.output_dir, need_crops=kfp.get("group_similar", False),
            min_conf=kfp["min_conf"], rearm_when_away=True)
    try:
        if asset.is_video:
            res = vd.detect_video(
                src, job.model.worker_path(), params, device, job.output_dir, progress, cancelled,
                on_frame=(lambda f, i, t, d: selector.feed(f, i, t, d)) if selector else None,
                status=(lambda: f" · {len(selector.result.keyframes)} keyframes") if selector else None)
        else:
            res = vd.detect_image(src, job.model.worker_path(), params, device, job.output_dir, progress)
    except vd.Cancelled:
        shutil.rmtree(job.output_dir, ignore_errors=True)
        Job.objects.filter(pk=job.pk).update(status=Job.CANCELLED, finished_at=timezone.now(), message="Cancelled")
        return
    except Exception as exc:
        log.exception("Detection job %s failed", job_id)
        Job.objects.filter(pk=job.pk).update(status=Job.FAILED, finished_at=timezone.now(),
                                             error=f"{exc.__class__.__name__}: {exc}"[:4000], message="Failed")
        return

    Job.objects.filter(pk=job.pk).update(message="Saving detections")
    job.detections.all().delete()
    rows = (Detection(job_id=job.pk, frame_idx=d["frame_idx"], t_s=d["t_s"], class_id=d["class_id"],
                      class_name=d["class_name"][:100], conf=d["conf"], x1=d["bbox"][0], y1=d["bbox"][1],
                      x2=d["bbox"][2], y2=d["bbox"][3], track_id=d["track_id"]) for d in res.detections)
    batch = []
    for row in rows:
        batch.append(row)
        if len(batch) >= BATCH:
            Detection.objects.bulk_create(batch)
            batch = []
    if batch:
        Detection.objects.bulk_create(batch)

    result = vd.summarise(res.detections, tracked=params.track)
    result.update(outputs=res.outputs, frames_total=res.frames_total, frames_processed=res.frames_processed,
                  seconds=res.seconds, fps_processed=res.fps_processed)

    if selector is not None:
        try:
            stats = _store_keyframes(job, selector.result.keyframes, device, kfp.get("group_similar", False),
                                     kfp["similarity_threshold"], cancelled)
            result.update(stats, kf_frames_detected=selector.result.frames_detected,
                          kf_stopped_at_max=selector.result.stopped_at_max)
        except Exception as exc:  # keep the detections even if keyframes can't be saved or grouped
            log.exception("Keyframes of job %s failed", job_id)
            result["keyframes_error"] = f"{exc.__class__.__name__}: {exc}"[:500] or "cancelled"

    if asset.is_video and res.detections:
        from vision.crops import extract_video_thumbs
        from vision.timeline import best_detections_per_track

        from .schemas import timeline_defaults
        from .timeline import compute_and_store_timeline

        Job.objects.filter(pk=job.pk).update(message="Building timeline")
        try:
            result["thumbs"] = extract_video_thumbs(src, best_detections_per_track(res.detections),
                                                    job.output_dir / "thumbs")
        except Exception:  # thumbnails are nice-to-have; never fail the job over them
            log.exception("Thumbnail extraction failed for job %s", job_id)
            result["thumbs"] = {}
        Job.objects.filter(pk=job.pk).update(result=result)
        compute_and_store_timeline(job, timeline_defaults(), dets=res.detections)
        job.refresh_from_db(fields=["result"])
        result = job.result

    Job.objects.filter(pk=job.pk).update(status=Job.DONE, progress=1.0, message="Done", result=result,
                                         finished_at=timezone.now())


def _start(job_id: str):
    """Mark a queued job as running. Returns (job, device) or (None, None) if it should not run."""
    from vision.device import resolve_device

    from .models import Job

    job = Job.objects.select_related("asset", "model", "project").get(pk=job_id)
    if job.status != Job.QUEUED:
        return None, None
    device = resolve_device()
    Job.objects.filter(pk=job.pk).update(status=Job.RUNNING, started_at=timezone.now(), device=device,
                                         message="Loading model", progress=0.0)
    return job, device


def _hooks(job):
    from .models import Job

    def progress(frac, msg):
        Job.objects.filter(pk=job.pk, status=Job.RUNNING).update(progress=round(frac, 4), message=msg[:255])

    def cancelled():
        return Job.objects.filter(pk=job.pk, status=Job.CANCELLING).exists()

    return progress, cancelled


def _finish(job, status, **fields):
    from .models import Job

    Job.objects.filter(pk=job.pk).update(status=status, finished_at=timezone.now(), **fields)


@shared_task(bind=True, name="jobs.run_keyframes", acks_late=True)
def run_keyframes(self, job_id: str):
    from vision import keyframes as vk
    from vision.detect import Cancelled

    from .models import Job

    job, device = _start(job_id)
    if job is None:
        return
    p = job.params
    params = vk.KeyframeParams(
        conf=p["conf"], imgsz=p["imgsz"],
        zone=(p["zone_left"], p["zone_top"], p["zone_right"], p["zone_bottom"]),
        use_motion=p["use_motion"], motion_method=p["motion_method"], min_motion_area=p["min_motion_area"],
        check_every_n=p["check_every_n"], cooldown_s=p["cooldown_s"], classes=p.get("classes") or None,
        max_keyframes=p["max_keyframes"], dedupe_hamming=p["dedupe_hamming"],
        save_annotated=p["save_annotated"], save_crops=p["save_crops"], crop_padding=p["crop_padding"],
    )
    progress, cancelled = _hooks(job)
    src = Path(settings.MEDIA_ROOT) / job.asset.file.name
    shutil.rmtree(job.output_dir, ignore_errors=True)
    try:
        res = vk.extract_keyframes(src, job.model.worker_path(), params, device, job.output_dir,
                                   need_crops=p.get("group_similar", False), progress=progress, cancelled=cancelled)
        stats = _store_keyframes(job, res.keyframes, device, p.get("group_similar", False),
                                 p["similarity_threshold"], cancelled)
    except Cancelled:
        shutil.rmtree(job.output_dir, ignore_errors=True)
        job.keyframes.all().delete()
        _finish(job, Job.CANCELLED, message="Cancelled")
        return
    except Exception as exc:
        log.exception("Keyframe job %s failed", job_id)
        _finish(job, Job.FAILED, error=f"{exc.__class__.__name__}: {exc}"[:4000], message="Failed")
        return

    result = {
        **stats,
        "frames_total": res.frames_total,
        "frames_checked": res.frames_checked,
        "frames_with_motion": res.frames_with_motion,
        "frames_detected": res.frames_detected,
        "stopped_at_max": res.stopped_at_max,
        "seconds": res.seconds,
    }
    _finish(job, Job.DONE, progress=1.0, message="Done", result=result)


def _store_keyframes(job, keyframes: list[dict], device: str, group_similar: bool, threshold: float,
                     cancelled) -> dict:
    """Save keyframes and their objects (and look-alike groups). Returns the summary fields for job.result."""
    from vision.detect import Cancelled

    from .models import Crop, Job, Keyframe

    Job.objects.filter(pk=job.pk).update(message="Saving keyframes")
    crop_rows = []
    for kf in keyframes:
        k = Keyframe.objects.create(
            job=job, number=kf["number"], frame_idx=kf["frame_idx"], t_s=kf["t"], image=kf["image"],
            annotated=kf["annotated"] or "", motion_area=kf["motion_area"],
            classes=sorted({d["class_name"] for d in kf["detections"]}), n_detections=len(kf["detections"]))
        for d in kf["detections"]:
            crop_rows.append(Crop(job=job, keyframe=k, class_id=d["class_id"], class_name=d["class_name"][:100],
                                  conf=d["conf"], bbox=d["bbox"], image=d["crop"] or "",
                                  track_id=d.get("track_id")))
    Crop.objects.bulk_create(crop_rows, batch_size=2000)
    n_groups = 0
    if group_similar and crop_rows:
        if cancelled():
            raise Cancelled()
        Job.objects.filter(pk=job.pk).update(message="Grouping similar objects", progress=0.99)
        n_groups = _group_crops(job, device, threshold)
    per_class: dict[str, int] = {}
    for kf in keyframes:
        for name in {d["class_name"] for d in kf["detections"]}:
            per_class[name] = per_class.get(name, 0) + 1
    return {"n_keyframes": len(keyframes), "n_crops": sum(1 for c in crop_rows if c.image),
            "n_groups": n_groups, "keyframes_per_class": dict(sorted(per_class.items(), key=lambda kv: -kv[1]))}


def _group_crops(job, device: str, threshold: float) -> int:
    import cv2
    import numpy as np

    from vision import similarity as vs
    from vision.weights import DEFAULT_CLS, bundled

    from .models import Crop, CropGroup

    crops = list(job.crops.exclude(image="").order_by("-conf"))
    images, keep = [], []
    for c in crops:
        img = cv2.imread(str(job.output_dir / c.image))
        if img is not None and img.size:
            images.append(img)
            keep.append(c)
    if not keep:
        return 0
    emb = vs.embed_images(images, str(bundled(DEFAULT_CLS)), device)
    raw = vs.l2norm(emb)
    labels = vs.group(emb, [c.class_name for c in keep], threshold)
    groups: dict[int, CropGroup] = {}
    members: dict[int, list] = {}
    for c, g in zip(keep, labels):
        members.setdefault(g, []).append(c)
    for g, cs in sorted(members.items()):
        groups[g] = CropGroup.objects.create(job=job, number=g + 1, class_name=cs[0].class_name, size=len(cs),
                                             cover=cs[0])  # highest-confidence member (crops sorted by conf)
    for c, g, vec in zip(keep, labels, raw):
        c.group = groups[g]
        c.embedding = np.asarray(vec, dtype=np.float32).tolist()
    Crop.objects.bulk_update(keep, ["group", "embedding"], batch_size=1000)
    return len(groups)


@shared_task(bind=True, name="jobs.run_panorama", acks_late=True)
def run_panorama(self, job_id: str):
    import dataclasses

    import cv2

    from vision import panorama as vp
    from vision.detect import Cancelled

    from .models import Job, Panorama

    job, device = _start(job_id)
    if job is None:
        return
    p = job.params
    names = {f.name for f in dataclasses.fields(vp.PanoramaParams)}
    params = vp.PanoramaParams(**{k: v for k, v in p.items() if k in names})
    params.mask_classes = p.get("mask_classes") or None
    progress, cancelled = _hooks(job)
    shutil.rmtree(job.output_dir, ignore_errors=True)
    infos: list = []
    try:
        progress(0.0, "Reading frames")
        if p.get("source") == "keyframes":
            src = Job.objects.get(pk=p["keyframe_job_id"])
            infos, images = [], []
            for kf in src.keyframes.filter(number__in=p["keyframes"]).order_by("t_s"):
                img = cv2.imread(str(src.output_dir / kf.image))
                if img is not None:
                    infos.append(vp.FrameInfo(n=len(infos) + 1, t=kf.t_s, frame_idx=kf.frame_idx))
                    images.append(vp.fit_long_edge(img, params.resize_long_edge))
            params.max_frames = max(params.max_frames, len(images))  # the user chose these frames: use them all
        else:
            infos, images = vp.sample_video(Path(settings.MEDIA_ROOT) / job.asset.file.name, params.start_s,
                                            params.end_s, params.interval_s, params.resize_long_edge, cancelled, progress)
        weights = job.model.worker_path() if (params.mask_objects and job.model) else None
        res = vp.make_panorama(infos, images, params, weights, device, job.output_dir, progress, cancelled)
    except Cancelled:
        shutil.rmtree(job.output_dir, ignore_errors=True)
        _finish(job, Job.CANCELLED, message="Cancelled")
        return
    except vp.StitchFailed as exc:
        _finish(job, Job.FAILED, error=str(exc), message="Could not stitch",
                result={"hint": exc.hint, "frames": [dataclasses.asdict(f) for f in infos]})
        return
    except Exception as exc:
        log.exception("Panorama job %s failed", job_id)
        _finish(job, Job.FAILED, error=f"{exc.__class__.__name__}: {exc}"[:4000], message="Failed",
                result={"frames": [dataclasses.asdict(f) for f in infos]})
        return

    used = sum(1 for f in res.frames if f.status == "used")
    Panorama.objects.update_or_create(job=job, defaults={"image": "panorama.jpg", "width": res.width,
                                                         "height": res.height, "n_frames": used})
    result = {
        "width": res.width, "height": res.height, "n_frames_read": len(res.frames), "n_frames_used": used,
        "cropped": res.cropped, "crop_kept": res.crop_kept, "output_scale": res.output_scale,
        "overlay_masked": res.overlay_masked, "warnings": res.warnings, "seconds": res.seconds,
        "frames": [dataclasses.asdict(f) for f in res.frames],
    }
    _finish(job, Job.DONE, progress=1.0, message="Done", result=result)


@shared_task(bind=True, name="jobs.run_satellite", acks_late=True)
def run_satellite(self, job_id: str):
    from vision import satellite as vsat
    from vision.detect import Cancelled

    from .models import Detection, Job

    job, device = _start(job_id)
    if job is None:
        return
    p = job.params
    params = vsat.SatelliteParams(
        conf=p["conf"], iou=p["iou"], imgsz=p["imgsz"], classes=p.get("classes") or None,
        tiling=p["tiling"], tile_size=p["tile_size"], tile_overlap=p["tile_overlap"],
        full_image_pass=p["full_image_pass"], rotation_passes=p.get("rotation_passes", False),
        bands=p.get("bands") or None, gsd_m=p.get("gsd_m") or 0.0,
    )
    progress, cancelled = _hooks(job)
    src = Path(settings.MEDIA_ROOT) / job.asset.file.name
    shutil.rmtree(job.output_dir, ignore_errors=True)
    try:
        res = vsat.analyse(src, job.model.worker_path(), params, device, job.output_dir, progress, cancelled)
    except Cancelled:
        shutil.rmtree(job.output_dir, ignore_errors=True)
        _finish(job, Job.CANCELLED, message="Cancelled")
        return
    except Exception as exc:
        log.exception("Satellite job %s failed", job_id)
        _finish(job, Job.FAILED, error=f"{exc.__class__.__name__}: {exc}"[:4000], message="Failed")
        return

    Job.objects.filter(pk=job.pk).update(message="Saving detections")
    job.detections.all().delete()
    rows = Detection.objects.bulk_create(
        [Detection(job_id=job.pk, frame_idx=0, class_id=d["class_id"], class_name=d["class_name"][:100],
                   conf=d["conf"], x1=d["bbox"][0], y1=d["bbox"][1], x2=d["bbox"][2], y2=d["bbox"][3],
                   polygon=d["polygon"], angle=d["angle"], lon=d.get("lon"), lat=d.get("lat"),
                   geo_polygon=d.get("geo_polygon"), length_m=d.get("length_m"), width_m=d.get("width_m"))
         for d in res.detections], batch_size=BATCH)
    Job.objects.filter(pk=job.pk).update(message="Cutting out objects", progress=0.98)
    try:
        n_crops = vsat.save_crops(res.image, [(r.pk, [r.x1, r.y1, r.x2, r.y2]) for r in rows], job.output_dir)
    except Exception:  # cut-outs are a convenience; never fail the run over them
        log.exception("Cut-outs failed for job %s", job_id)
        n_crops = 0
    res.image = None

    from vision.detect import summarise

    result = summarise([{**d, "t_s": None} for d in res.detections], tracked=False)
    t = res.tiles
    result.update(
        outputs=res.outputs, width=res.width, height=res.height, geo=res.geo, gsd_m=res.gsd_m,
        gsd_source=res.gsd_source, view_scale=res.view_scale, annotated_scale=res.annotated_scale,
        tiles=t.tiles, tile_grid=list(t.tile_grid), raw_detections=t.raw_detections, merged_away=t.merged_away,
        rotations=t.rotations, found_by_rotation=t.found_by_rotation,
        model_task=t.task, warnings=res.warnings, seconds=res.seconds, crops=n_crops,
    )
    _finish(job, Job.DONE, progress=1.0, message="Done", result=result)


@shared_task(bind=True, name="jobs.run_export", acks_late=True)
def run_export(self, job_id: str):
    from .export import Cancelled, build_export  # no cv2/torch needed: exports only copy and describe files
    from .models import Job

    job = Job.objects.select_related("project", "created_by").get(pk=job_id)
    if job.status != Job.QUEUED:
        return
    Job.objects.filter(pk=job.pk).update(status=Job.RUNNING, started_at=timezone.now(), message="Collecting",
                                         progress=0.0, device="")
    progress, cancelled = _hooks(job)
    shutil.rmtree(job.output_dir, ignore_errors=True)
    try:
        result = build_export(job, progress, cancelled)
    except Cancelled:
        shutil.rmtree(job.output_dir, ignore_errors=True)
        _finish(job, Job.CANCELLED, message="Cancelled")
        return
    except Exception as exc:
        log.exception("Export job %s failed", job_id)
        shutil.rmtree(job.output_dir, ignore_errors=True)
        _finish(job, Job.FAILED, error=f"{exc.__class__.__name__}: {exc}"[:4000], message="Failed")
        return
    _finish(job, Job.DONE, progress=1.0, message="Done", result=result)


@shared_task(bind=True, name="jobs.run_fetch", acks_late=True)
def run_fetch(self, job_id: str):
    """Download a video from a web page with yt-dlp and add it to the project like an upload."""
    from assets.services import ingest_path, limits_from_settings
    from assets.validation import UploadRejected
    from vision import fetch as vf

    from .models import Job

    job = Job.objects.select_related("project", "created_by").get(pk=job_id)
    if job.status != Job.QUEUED:
        return
    Job.objects.filter(pk=job.pk).update(status=Job.RUNNING, started_at=timezone.now(), message="Starting",
                                         progress=0.0, device="")
    progress, cancelled = _hooks(job)
    limits = limits_from_settings()
    work = Path(settings.UPLOAD_TMP_DIR) / f"fetch-{job.pk}"
    shutil.rmtree(work, ignore_errors=True)
    p = job.params
    try:
        got = vf.fetch(p["url"], work, max_bytes=limits.max_bytes, max_seconds=limits.max_video_seconds,
                       start_s=p.get("start_s"), end_s=p.get("end_s"), progress=progress, cancelled=cancelled)
        progress(0.95, "Checking the file")
        asset = ingest_path(job.project, got.path, got.original_name, job.created_by, limits, source=got.source)
    except vf.Cancelled:
        _finish(job, Job.CANCELLED, message="Cancelled")
        return
    except (vf.FetchError, UploadRejected) as exc:
        _finish(job, Job.FAILED, error=str(exc)[:4000], message=str(exc)[:255])
        return
    except Exception as exc:
        log.exception("Fetch job %s failed", job_id)
        _finish(job, Job.FAILED, error=f"{exc.__class__.__name__}: {exc}"[:4000], message="Failed")
        return
    finally:
        shutil.rmtree(work, ignore_errors=True)
    _finish(job, Job.DONE, progress=1.0, message="Done",
            result={"asset_id": str(asset.pk), "name": asset.original_name, "title": got.source.get("title"),
                    "site": got.source.get("site"), "size_bytes": asset.size_bytes,
                    "duration_s": asset.duration_s})
