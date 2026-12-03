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
