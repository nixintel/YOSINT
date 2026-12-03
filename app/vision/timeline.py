"""Turn per-frame detections into a timeline of objects. Pure Python (no numpy/torch), so the
web container can recompute it instantly when the user changes the settings.

Pipeline
  1. group detections by raw tracker ID
  2. stitch: a track that starts shortly after another track of the same class ended, close to
     where that one was last seen, is treated as the same object (fixes tracker ID switches
     after occlusion, which otherwise inflate object counts)
  3. split each object's detection times into visible segments wherever the gap > merge_gap_s
  4. drop objects visible for less than min_duration_s in total (flicker / false positives)
Without tracking there are no identities, so each class gets one "presence" row instead.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass


@dataclass
class TimelineParams:
    merge_gap_s: float = 1.0
    min_duration_s: float = 0.5
    stitch: bool = True
    stitch_gap_s: float = 1.5
    stitch_dist: float = 0.10  # fraction of the frame diagonal


def _center(b):
    return ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)


def _segments(times: list[float], gap: float) -> list[list[float]]:
    segs: list[list[float]] = []
    for t in times:
        if segs and t - segs[-1][1] <= gap:
            segs[-1][1] = t
        else:
            segs.append([t, t])
    return segs


def _seg_duration(segs, sample_s: float) -> float:
    # A single sample still represents one sampling interval of visibility.
    return sum((e - s) + sample_s for s, e in segs)


def build_timeline(dets: list[dict], *, duration_s: float, fps: float, frame_w: int, frame_h: int,
                   vid_stride: int, tracked: bool, params: TimelineParams) -> dict:
    """dets: dicts with t_s, frame_idx, class_id, class_name, conf, bbox [x1,y1,x2,y2], track_id."""
    fps = fps or 25.0
    sample_s = max(vid_stride, 1) / fps
    gap = max(params.merge_gap_s, 1.5 * sample_s)  # never split on the sampling interval itself
    diag = math.hypot(frame_w or 1, frame_h or 1)

    class_stats: dict[str, dict] = {}
    for d in dets:
        s = class_stats.setdefault(d["class_name"], {"name": d["class_name"], "class_id": d["class_id"],
                                                     "detections": 0})
        s["detections"] += 1

    if tracked and any(d.get("track_id") is not None for d in dets):
        objects = _tracked_objects(dets, params, gap, sample_s, diag)
    else:
        objects = _presence_rows(dets, gap, sample_s)
    objects = [o for o in objects if o["duration"] >= params.min_duration_s]
    objects.sort(key=lambda o: (o["start"], o["class_name"]))
    for i, o in enumerate(objects, 1):
        o["id"] = i

    for s in class_stats.values():
        s["objects"] = sum(1 for o in objects if o["class_name"] == s["name"]) if tracked else None
    classes = sorted(class_stats.values(), key=lambda s: (-s["detections"], s["name"]))

    return {
        "params": asdict(params),
        "tracked": tracked,
        "duration_s": round(duration_s, 3),
        "bin_s": 1,
        "classes": classes,
        "objects": objects,
        "counts": _counts_per_second(dets, duration_s),
    }


def _tracked_objects(dets, params, gap, sample_s, diag) -> list[dict]:
    raw: dict[int, dict] = {}
    for d in dets:
        tid = d.get("track_id")
        if tid is None or d["t_s"] is None:
            continue
        r = raw.setdefault(tid, {"track_id": tid, "class_name": d["class_name"], "class_id": d["class_id"],
                                 "dets": []})
        r["dets"].append(d)
    for r in raw.values():
        r["dets"].sort(key=lambda d: d["t_s"])
        r["start"], r["end"] = r["dets"][0]["t_s"], r["dets"][-1]["t_s"]
        r["first_bbox"], r["last_bbox"] = r["dets"][0]["bbox"], r["dets"][-1]["bbox"]
        r["best"] = max(r["dets"], key=lambda d: d["conf"])

    # Greedy stitching in start order: attach each track to the best open object of the same class.
    objs: list[dict] = []
    for r in sorted(raw.values(), key=lambda r: r["start"]):
        target = None
        if params.stitch:
            best_score = None
            for o in objs:
                if o["class_name"] != r["class_name"]:
                    continue
                dt = r["start"] - o["end"]
                if dt < 0 or dt > params.stitch_gap_s:
                    continue
                (ax, ay), (bx, by) = _center(o["last_bbox"]), _center(r["first_bbox"])
                dist = math.hypot(ax - bx, ay - by) / diag
                if dist > params.stitch_dist:
                    continue
                score = dist + dt / max(params.stitch_gap_s, 1e-6) * params.stitch_dist
                if best_score is None or score < best_score:
                    target, best_score = o, score
        if target is None:
            target = {"class_name": r["class_name"], "class_id": r["class_id"], "tracks": []}
            objs.append(target)
        target["tracks"].append(r)
        target["end"], target["last_bbox"] = r["end"], r["last_bbox"]

    out = []
    for o in objs:
        times = sorted(d["t_s"] for r in o["tracks"] for d in r["dets"])
        segs = _segments(times, gap)
        best_track = max(o["tracks"], key=lambda r: r["best"]["conf"])
        b = best_track["best"]
        out.append({
            "class_name": o["class_name"], "class_id": o["class_id"],
            "start": round(segs[0][0], 3), "end": round(segs[-1][1], 3),
            "duration": round(_seg_duration(segs, sample_s), 3),
            "segments": [[round(s, 3), round(e, 3)] for s, e in segs],
            "max_conf": round(b["conf"], 4),
            "detections": len(times),
            "raw_track_ids": [r["track_id"] for r in o["tracks"]],
            "best": {"track_id": best_track["track_id"], "frame_idx": b["frame_idx"], "t": b["t_s"],
                     "bbox": b["bbox"], "conf": b["conf"]},
        })
    return out


def _presence_rows(dets, gap, sample_s) -> list[dict]:
    by_class: dict[str, list[dict]] = {}
    for d in dets:
        if d["t_s"] is not None:
            by_class.setdefault(d["class_name"], []).append(d)
    out = []
    for name, ds in by_class.items():
        times = sorted({d["t_s"] for d in ds})
        segs = _segments(times, gap)
        b = max(ds, key=lambda d: d["conf"])
        out.append({
            "class_name": name, "class_id": ds[0]["class_id"],
            "start": round(segs[0][0], 3), "end": round(segs[-1][1], 3),
            "duration": round(_seg_duration(segs, sample_s), 3),
            "segments": [[round(s, 3), round(e, 3)] for s, e in segs],
            "max_conf": round(b["conf"], 4), "detections": len(ds), "raw_track_ids": [],
            "best": {"track_id": None, "frame_idx": b["frame_idx"], "t": b["t_s"], "bbox": b["bbox"],
                     "conf": b["conf"]},
        })
    return out


def _counts_per_second(dets, duration_s) -> dict[str, list[int]]:
    """For each class and each second: the most objects visible at once in any analysed frame."""
    n_bins = max(1, math.ceil(duration_s or 0))
    per_frame: dict[tuple[str, int], int] = {}
    frame_t: dict[int, float] = {}
    for d in dets:
        if d["t_s"] is None:
            continue
        key = (d["class_name"], d["frame_idx"])
        per_frame[key] = per_frame.get(key, 0) + 1
        frame_t[d["frame_idx"]] = d["t_s"]
    counts: dict[str, list[int]] = {}
    for (name, fidx), n in per_frame.items():
        arr = counts.setdefault(name, [0] * n_bins)
        b = min(int(frame_t[fidx]), n_bins - 1)
        arr[b] = max(arr[b], n)
    return counts


def best_detections_per_track(dets: list[dict]) -> dict[str, dict]:
    """Highest-confidence detection for each raw track (or each class when untracked).
    Keys: 't<track_id>' or 'c<class_id>'. Used to cut one thumbnail per track."""
    best: dict[str, dict] = {}
    for d in dets:
        key = f"t{d['track_id']}" if d.get("track_id") is not None else f"c{d['class_id']}"
        if key not in best or d["conf"] > best[key]["conf"]:
            best[key] = d
    return best
