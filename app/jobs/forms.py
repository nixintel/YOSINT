"""Turn a submitted analysis form (or settings form) into a validated DetectParams."""

from .schemas import DetectParams


def detect_params_from_post(post) -> DetectParams:
    data = {
        "model_id": post.get("model_id") or None,
        "conf": post.get("conf") or 0.25,
        "imgsz": post.get("imgsz") or 640,
        "classes": [int(c) for c in post.getlist("classes") if str(c).strip().lstrip("-").isdigit()],
        "vid_stride": post.get("vid_stride") or 1,
        "track": post.get("track") in ("on", "1", "true", "True"),
        "tracker": post.get("tracker") or "bytetrack",
    }
    return DetectParams(**data)


def timeline_params_from_post(post):
    from .schemas import TimelineParams

    return TimelineParams(
        merge_gap_s=post.get("merge_gap_s") or 0,
        min_duration_s=post.get("min_duration_s") or 0,
        stitch=post.get("stitch") in ("on", "1", "true", "True"),
        stitch_gap_s=post.get("stitch_gap_s") or 0,
        stitch_dist=post.get("stitch_dist") or 0,
    )
