"""Project export: one ZIP with the files, every finished run's results and a provenance manifest.

Runs in the worker (it can take a while for big videos) but needs neither OpenCV nor torch: it only copies and
describes files that the analysis runs already wrote.

Layout:
    README.txt                      what is where
    manifest.json                   project, options, files, runs, and the sha256 of every file in the ZIP
    files/<original name>           uploaded files (re-hashed and checked against the hash taken at upload)
    files/files.csv
    runs/<date>_<type>_<file>_<id>/ one folder per run, with run.json (settings, model, device, times) and
                                    whatever that run produced: detections.csv, annotated media, timeline,
                                    keyframes, cut-outs, panorama, GeoJSON, YOLO labels
"""

from __future__ import annotations

import csv
import hashlib
import json
import zipfile
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from django.conf import settings
from django.db.models import Q

from vision.cropbox import crop_rel, safe_name

from .models import Job

CHUNK = 1024 * 1024


class Cancelled(Exception):
    pass


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


class _HashingText:
    """Minimal text sink for csv.writer: encodes, hashes and writes to a binary ZIP entry."""

    def __init__(self, raw):
        self.raw, self.h = raw, hashlib.sha256()

    def write(self, s: str):
        b = s.encode("utf-8")
        self.h.update(b)
        self.raw.write(b)
        return len(s)


class ExportZip:
    """A ZipFile that remembers the sha256 of everything written, for the manifest."""

    def __init__(self, path: Path):
        self.z = zipfile.ZipFile(path, "w", allowZip64=True)
        self.contents: dict[str, str] = {}

    def file(self, src: Path, arc: str, compress: bool = False) -> str | None:
        """Copy a file in. Returns its sha256, or None if it doesn't exist."""
        if not src.is_file():
            return None
        digest = _sha256(src)
        self.z.write(src, arc, compress_type=zipfile.ZIP_DEFLATED if compress else zipfile.ZIP_STORED)
        self.contents[arc] = digest
        return digest

    def text(self, arc: str, text: str):
        data = text.encode("utf-8")
        self.z.writestr(arc, data, compress_type=zipfile.ZIP_DEFLATED)
        self.contents[arc] = hashlib.sha256(data).hexdigest()

    def json(self, arc: str, obj):
        self.text(arc, json.dumps(obj, indent=1, default=str, ensure_ascii=False))

    @contextmanager
    def csv(self, arc: str):
        """Stream a CSV straight into the ZIP (detection tables can be large)."""
        info = zipfile.ZipInfo(arc, date_time=datetime.now().timetuple()[:6])
        info.compress_type = zipfile.ZIP_DEFLATED
        with self.z.open(info, "w", force_zip64=True) as raw:
            sink = _HashingText(raw)
            yield csv.writer(sink)
        self.contents[arc] = sink.h.hexdigest()

    def close(self):
        self.z.close()


def _iso(dt):
    return dt.isoformat() if dt else None


def _unique(name: str, used: set) -> str:
    stem, suffix = Path(name).stem, Path(name).suffix
    out, n = name, 2
    while out.lower() in used:
        out = f"{stem}_{n}{suffix}"
        n += 1
    used.add(out.lower())
    return out


def _tag_map(model, fk: str, **filters) -> dict:
    """{object id: [tag names]} for objects matching filters (one query)."""
    out: dict = {}
    for oid, name in (model.tags.through.objects.filter(**filters).order_by("tag__name")
                      .values_list(fk, "tag__name")):
        out.setdefault(oid, []).append(name)
    return out


def select(job: Job):
    """The files and finished runs an export job covers."""
    p = job.params
    project = job.project
    assets = project.assets.select_related("uploaded_by").prefetch_related("tags").order_by("uploaded_at")
    runs = (project.jobs.filter(status=Job.DONE).exclude(type__in=Job.NOT_ANALYSIS)
            .select_related("asset", "model", "created_by").prefetch_related("tags").order_by("created_at"))
    if p.get("tag"):
        assets = assets.filter(tags__name__iexact=p["tag"]).distinct()
        runs = runs.filter(Q(tags__name__iexact=p["tag"]) | Q(asset__tags__name__iexact=p["tag"])).distinct()
    return (list(assets) if p.get("include_originals", True) else [],
            list(runs) if p.get("include_runs", True) else [])


def build_export(job: Job, progress, cancelled) -> dict:
    p = job.params
    project = job.project
    assets, runs = select(job)
    out_dir = job.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    zip_name = f"{safe_name(project.name)}_export.zip"
    total = max(1, len(assets) + len(runs))
    done = 0
    zf = ExportZip(out_dir / zip_name)
    manifest = {
        "yosint_version": settings.YOSINT_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "created_by": job.created_by.username if job.created_by else None,
        "export_job_id": str(job.pk),
        "project": {"id": str(project.pk), "name": project.name, "description": project.description,
                    "owner": project.owner.username, "created_at": _iso(project.created_at)},
        "options": p,
        "tags": list(project.tags.values_list("name", flat=True)),
        "files": [], "runs": [], "contents": zf.contents,
    }
    try:
        # ---- original files
        used: set = set()
        file_rows = []
        for a in assets:
            if cancelled():
                raise Cancelled
            progress(done / total, f"Copying {a.original_name}")
            arc = "files/" + _unique(safe_name(a.original_name), used)
            digest = zf.file(Path(settings.MEDIA_ROOT) / a.file.name, arc)
            entry = {
                "path": arc if digest else None, "id": str(a.pk), "original_name": a.original_name,
                "kind": a.kind, "mime": a.mime, "size_bytes": a.size_bytes,
                "sha256_at_upload": a.sha256, "sha256_at_export": digest,
                "verified": digest == a.sha256 if digest else False,
                "width": a.width, "height": a.height, "duration_s": a.duration_s, "fps": a.fps,
                "uploaded_at": _iso(a.uploaded_at), "uploaded_by": a.uploaded_by.username if a.uploaded_by else None,
                "tags": sorted(t.name for t in a.tags.all()), "notes": a.notes,
                "gps_exif": (a.metadata.get("exif") or {}).get("gps_decimal"), "georeferenced": bool(a.geo),
                "source": a.metadata.get("source"),  # downloaded from a link: where, when, by which yt-dlp
            }
            manifest["files"].append(entry)
            file_rows.append(entry)
            done += 1
        if assets:
            with zf.csv("files/files.csv") as w:
                w.writerow(["path", "original_name", "kind", "size_bytes", "sha256_at_upload", "sha256_at_export",
                            "verified", "uploaded_at", "uploaded_by", "tags", "notes", "source_url"])
                for e in file_rows:
                    w.writerow([e["path"], e["original_name"], e["kind"], e["size_bytes"], e["sha256_at_upload"],
                                e["sha256_at_export"], e["verified"], e["uploaded_at"], e["uploaded_by"],
                                "; ".join(e["tags"]), e["notes"], (e["source"] or {}).get("webpage_url", "")])

        # ---- runs
        for r in runs:
            if cancelled():
                raise Cancelled
            progress(done / total, f"Adding {r.get_type_display().lower()} of "
                                   f"{r.asset.original_name if r.asset else 'project'}")
            stem = safe_name(Path(r.asset.original_name).stem) if r.asset else "project"
            folder = f"runs/{r.created_at:%Y%m%d-%H%M%S}_{r.type}_{stem}_{str(r.pk)[:8]}/"
            files = _add_run(zf, r, folder, stem, p)
            info = {
                "id": str(r.pk), "type": r.type, "folder": folder,
                "file": r.asset.original_name if r.asset else None,
                "file_sha256": r.asset.sha256 if r.asset else None,
                "model": r.model_snapshot, "params": r.params, "device": r.device,
                "created_by": r.created_by.username if r.created_by else None,
                "created_at": _iso(r.created_at), "started_at": _iso(r.started_at),
                "finished_at": _iso(r.finished_at), "batch": str(r.batch) if r.batch else None,
                "tags": sorted(t.name for t in r.tags.all()), "notes": r.notes, "summary": r.result,
                "outputs": files,
            }
            zf.json(folder + "run.json", info)
            manifest["runs"].append({k: v for k, v in info.items() if k != "summary"})
            done += 1

        progress(0.99, "Writing manifest")
        zf.text("README.txt", _readme(project, p, len(assets), len(runs)))
        contents = dict(zf.contents)  # the manifest can't list its own hash
        manifest["contents"] = contents
        zf.json("manifest.json", manifest)
    finally:
        zf.close()
    size = (out_dir / zip_name).stat().st_size
    return {
        "outputs": {"export": zip_name}, "size_bytes": size, "n_files": len(assets), "n_runs": len(runs),
        "n_entries": len(contents) + 1,
        "unverified": [f["original_name"] for f in manifest["files"] if not f["verified"]],
        "runs_by_type": {t: sum(1 for r in runs if r.type == t) for t in sorted({r.type for r in runs})},
    }


# ---------------------------------------------------------------- per run

def _class_names(job: Job, seen: dict) -> list[str]:
    """Class names indexed by class id (for YOLO labels): from the model, else from what was detected."""
    names = {int(k): v for k, v in ((job.model.class_names if job.model else None) or {}).items()}
    for k, v in seen.items():
        names.setdefault(int(k), v)
    if not names:
        return []
    return [names.get(i, f"class_{i}") for i in range(max(names) + 1)]


def _yolo_box(x1, y1, x2, y2, w, h) -> str:
    cx, cy, bw, bh = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h, (x2 - x1) / w, (y2 - y1) / h
    return " ".join(f"{min(max(v, 0.0), 1.0):.6f}" for v in (cx, cy, bw, bh))


def _add_run(zf: ExportZip, r: Job, folder: str, stem: str, p: dict) -> list[str]:
    before = set(zf.contents)
    media, labels = p.get("include_media", True), p.get("include_labels", True)
    out = r.output_dir
    res = r.result or {}
    if r.type in (Job.DETECT, Job.SATELLITE):
        _detections(zf, r, folder, stem, labels)
        for key, name in (res.get("outputs") or {}).items():
            if media and key == "annotated":
                zf.file(out / Path(name).name, folder + f"annotated{Path(name).suffix}")
    if r.type == Job.DETECT and res.get("timeline"):
        _timeline(zf, r, folder)
    if r.type == Job.SATELLITE:
        _satellite_extras(zf, r, folder, stem, media)
    if r.type == Job.KEYFRAMES or (r.type == Job.DETECT and res.get("n_keyframes")):
        _keyframes(zf, r, folder, media, labels)
    if r.type == Job.PANORAMA:
        pano = getattr(r, "panorama", None)
        if pano and media:
            zf.file(out / pano.image, folder + "panorama.jpg")
    return sorted(k[len(folder):] for k in set(zf.contents) - before)


def _detections(zf: ExportZip, r: Job, folder: str, stem: str, labels: bool):
    from .models import Detection

    sat = r.type == Job.SATELLITE
    fields = (["id", "class_id", "class_name", "conf", "x1", "y1", "x2", "y2", "angle", "polygon", "length_m",
               "width_m", "lon", "lat"] if sat else
              ["id", "frame_idx", "t_s", "class_id", "class_name", "conf", "x1", "y1", "x2", "y2", "track_id"])
    tags = _tag_map(Detection, "detection_id", detection__job=r)
    seen: dict = {}
    with zf.csv(folder + "detections.csv") as w:
        w.writerow(fields + ["tags"])
        for row in r.detections.order_by("id").values_list(*fields).iterator(chunk_size=5000):
            d = dict(zip(fields, row))
            seen.setdefault(d["class_id"], d["class_name"])
            vals = [";".join(f"{q[0]:.2f} {q[1]:.2f}" for q in v) if isinstance(v, list) else v for v in row]
            w.writerow(vals + ["; ".join(tags.get(d["id"], []))])
    # YOLO labels: images only (a video's labels would need its frames)
    if not labels or not r.asset or r.asset.is_video:
        return
    w_px = (r.result or {}).get("width") or r.asset.width
    h_px = (r.result or {}).get("height") or r.asset.height
    if not (w_px and h_px):
        return
    names = _class_names(r, seen)
    lines = []
    for d in r.detections.order_by("id").values("class_id", "x1", "y1", "x2", "y2", "polygon"):
        if sat:  # YOLO OBB: class x1 y1 x2 y2 x3 y3 x4 y4 (normalised corners)
            poly = d["polygon"] or [[d["x1"], d["y1"]], [d["x2"], d["y1"]], [d["x2"], d["y2"]], [d["x1"], d["y2"]]]
            lines.append(f"{d['class_id']} " + " ".join(
                f"{min(max(x / w_px, 0.0), 1.0):.6f} {min(max(y / h_px, 0.0), 1.0):.6f}" for x, y in poly))
        else:
            lines.append(f"{d['class_id']} {_yolo_box(d['x1'], d['y1'], d['x2'], d['y2'], w_px, h_px)}")
    zf.text(folder + f"labels/{stem}.txt", "\n".join(lines) + ("\n" if lines else ""))
    zf.text(folder + "labels/classes.txt", "\n".join(names) + "\n")


def _timeline(zf: ExportZip, r: Job, folder: str):
    from .timeline import TIMELINE_CSV_HEADER, timeline_csv_row

    with zf.csv(folder + "timeline.csv") as w:
        w.writerow(TIMELINE_CSV_HEADER)
        for o in r.tracked_objects.all():
            w.writerow(timeline_csv_row(o))


def _satellite_extras(zf: ExportZip, r: Job, folder: str, stem: str, media: bool):
    res = r.result or {}
    if res.get("geo"):
        from vision.geo import geojson

        rows = r.detections.exclude(geo_polygon=None).values("id", "class_id", "class_name", "conf", "angle",
                                                             "length_m", "width_m", "lon", "lat", "geo_polygon")
        props = {"job_id": str(r.pk), "asset": r.asset.original_name, "asset_sha256": r.asset.sha256,
                 "model": r.model_snapshot.get("name"), "model_sha256": r.model_snapshot.get("sha256"),
                 "conf_threshold": r.params.get("conf"), "crs_of_source": res["geo"].get("crs")}
        zf.text(folder + "detections.geojson", json.dumps(geojson(list(rows), props)))
    if media and res.get("crops"):
        for rank, d in enumerate(r.detections.order_by("-conf", "id").values("id", "class_name", "conf"), 1):
            cls = safe_name(d["class_name"])
            zf.file(r.output_dir / crop_rel(d["id"]), folder + f"cutouts/{cls}/{stem}_{rank:04d}_{cls}_{d['conf']:.2f}.jpg")


def _keyframes(zf: ExportZip, r: Job, folder: str, media: bool, labels: bool):
    from .models import CropGroup, Keyframe

    kf_tags = _tag_map(Keyframe, "keyframe_id", keyframe__job=r)
    g_tags = _tag_map(CropGroup, "cropgroup_id", cropgroup__job=r)
    kfs = list(r.keyframes.prefetch_related("crops__group"))
    seen: dict = {}
    with zf.csv(folder + "keyframes.csv") as w:
        w.writerow(["number", "t_s", "frame_idx", "image", "annotated", "classes", "detections", "tags", "notes"])
        for kf in kfs:
            w.writerow([kf.number, kf.t_s, kf.frame_idx, kf.image if media else "",
                        (kf.annotated or "") if media else "", "; ".join(kf.classes), kf.n_detections,
                        "; ".join(kf_tags.get(kf.pk, [])), kf.notes])
    rows = []  # copy the cut-outs first: the ZIP takes one open entry at a time, so not while the CSV is open
    for kf in kfs:
        for c in kf.crops.all():
            seen.setdefault(c.class_id, c.class_name)
            arc = ""
            if media and c.image:
                sub = f"group_{c.group.number:03d}_{safe_name(c.class_name)}" if c.group else safe_name(c.class_name)
                arc = f"cutouts/{sub}/{Path(c.image).name}"
                if not zf.file(r.output_dir / c.image, folder + arc):
                    arc = ""
            rows.append([kf.number, kf.t_s, c.class_id, c.class_name, c.conf, *list(c.bbox)[:4],
                         c.group.number if c.group else "", arc, "" if c.track_id is None else c.track_id])
    with zf.csv(folder + "objects.csv") as w:
        w.writerow(["keyframe", "t_s", "class_id", "class_name", "conf", "x1", "y1", "x2", "y2", "group", "cut_out",
                    "track_id"])
        w.writerows(rows)
    groups = list(r.crop_groups.all())
    if groups:
        with zf.csv(folder + "groups.csv") as w:
            w.writerow(["group", "class_name", "size", "label", "tags", "notes"])
            for g in groups:
                w.writerow([g.number, g.class_name, g.size, g.label, "; ".join(g_tags.get(g.pk, [])), g.notes])
    if media:
        for kf in kfs:
            zf.file(r.output_dir / kf.image, folder + kf.image)
            if kf.annotated:
                zf.file(r.output_dir / kf.annotated, folder + kf.annotated)
    if labels and media and kfs:  # YOLO labels next to the clean keyframes: a ready-made training set
        from PIL import Image

        for kf in kfs:
            img = r.output_dir / kf.image
            if not img.is_file():
                continue
            with Image.open(img) as im:
                w_px, h_px = im.size
            lines = [f"{c.class_id} {_yolo_box(*list(c.bbox)[:4], w_px, h_px)}" for c in kf.crops.all()
                     if len(c.bbox) >= 4]
            zf.text(folder + f"labels/{Path(kf.image).stem}.txt", "\n".join(lines) + ("\n" if lines else ""))
        zf.text(folder + "labels/classes.txt", "\n".join(_class_names(r, seen)) + "\n")


def _readme(project, p: dict, n_files: int, n_runs: int) -> str:
    scope = f"only files and runs tagged '{p['tag']}'" if p.get("tag") else "the whole project"
    return f"""YOSINT export of "{project.name}" ({scope})
Created {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC with YOSINT {settings.YOSINT_VERSION}.

{n_files} original file(s), {n_runs} finished analysis run(s).

manifest.json
    Who exported what and when; each file's sha256 at upload and at export (verified = unchanged);
    each run's model (name + sha256), exact settings, device and times; tags and notes;
    and "contents": the sha256 of every other file in this ZIP.

files/
    The uploaded files, named after their original names. files.csv lists them with hashes, tags and notes.

runs/<date>_<type>_<file>_<id>/
    run.json          settings, model, device, times, summary, tags, notes
    detections.csv    one row per detection (boxes in original pixels; tags of tagged objects)
    annotated.*       the result with boxes drawn on it
    timeline.csv      video runs: one row per tracked object (first/last seen, visible time)
    keyframes/        keyframe runs: clean frames (kfNNNN.jpg) and with boxes (kfNNNN_annotated.jpg)
    keyframes.csv, objects.csv, groups.csv   keyframe runs: frames, objects in them, look-alike groups
    cutouts/          each detected object as its own image (per class, or per look-alike group)
    panorama.jpg      panorama runs
    detections.geojson  georeferenced satellite runs (WGS84; opens in QGIS / Google Earth)
    labels/           YOLO-format labels (class cx cy w h, normalised; satellite runs use the OBB format
                      class x1 y1 ... x4 y4) with classes.txt. Image runs pair with the file in files/;
                      keyframe runs pair with keyframes/kfNNNN.jpg.

Detections are model output, not ground truth: check them before relying on them.
"""
