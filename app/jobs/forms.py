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
    if _on(post, "with_keyframes"):
        def val(name, default):
            v = post.get(name)
            return default if v in (None, "") else v

        data["keyframes"] = {
            "min_conf": val("kf_min_conf", 0.5),
            "zone_left": val("zone_left", 0), "zone_top": val("zone_top", 0),
            "zone_right": val("zone_right", 1), "zone_bottom": val("zone_bottom", 1),
            "cooldown_s": val("cooldown_s", 3), "max_keyframes": val("max_keyframes", 500),
            "dedupe_hamming": val("dedupe_hamming", 6),
            "save_annotated": _on(post, "save_annotated"), "save_crops": _on(post, "save_crops"),
            "crop_padding": val("crop_padding", 0.1), "group_similar": _on(post, "group_similar"),
            "similarity_threshold": val("similarity_threshold", 0.55),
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


def _on(post, name) -> bool:
    return post.get(name) in ("on", "1", "true", "True")


def keyframe_params_from_post(post):
    from .schemas import KeyframeParams

    def val(name, default):
        v = post.get(name)
        return default if v in (None, "") else v

    return KeyframeParams(
        model_id=post.get("model_id") or None,
        conf=val("conf", 0.5), imgsz=val("imgsz", 640),
        zone_left=val("zone_left", 0), zone_top=val("zone_top", 0),
        zone_right=val("zone_right", 1), zone_bottom=val("zone_bottom", 1),
        use_motion=_on(post, "use_motion"), motion_method=val("motion_method", "mog2"),
        min_motion_area=val("min_motion_area", 500), check_every_n=val("check_every_n", 2),
        cooldown_s=val("cooldown_s", 3), max_keyframes=val("max_keyframes", 500),
        dedupe_hamming=val("dedupe_hamming", 6),
        classes=[int(c) for c in post.getlist("classes") if str(c).strip().isdigit()],
        save_annotated=_on(post, "save_annotated"), save_crops=_on(post, "save_crops"),
        crop_padding=val("crop_padding", 0.1), group_similar=_on(post, "group_similar"),
        similarity_threshold=val("similarity_threshold", 0.55),
    )


def panorama_params_from_post(post, base=None):
    """`base` (a PanoramaParams) supplies values for fields the form doesn't send (e.g. the short keyframes form)."""
    from .schemas import PanoramaParams

    data = (base or PanoramaParams()).model_dump()
    simple = ["start_s", "end_s", "interval_s", "max_frames", "blur_reject", "resize_long_edge", "mask_conf",
              "mask_padding", "stitch_mode", "features", "match_conf", "conf_thresh", "warp", "wave_correct", "seam",
              "expos_comp", "blend", "blend_strength", "registration_resol", "seam_resol", "max_output_mp"]
    for name in simple:
        v = post.get(name)
        if v not in (None, ""):
            data[name] = v
    if "model_id" in post:
        data["model_id"] = post.get("model_id") or None
    if post.get("checkboxes") == "1":  # the full form: unticked boxes are absent from POST, so read them all
        for name in ("mask_objects", "mask_overlays", "crop_borders"):
            data[name] = _on(post, name)
    if post.get("mask_classes_sent") == "1":
        data["mask_classes"] = [int(c) for c in post.getlist("mask_classes") if str(c).strip().isdigit()]
    if post.get("keyframes") is not None:
        data["keyframes"] = [int(n) for n in post.getlist("keyframes") if str(n).strip().isdigit()]
    return PanoramaParams(**data)


def satellite_params_from_post(post):
    from .schemas import SatelliteParams

    def val(name, default):
        v = post.get(name)
        return default if v in (None, "") else v

    bands = [b.strip() for b in str(post.get("bands") or "").replace(" ", ",").split(",") if b.strip()]
    if any(not b.isdigit() for b in bands):
        bands = ["0"]  # let the schema reject it with a readable message
    return SatelliteParams(
        model_id=post.get("model_id") or None,
        conf=val("conf", 0.25), iou=val("iou", 0.5), imgsz=val("imgsz", 1024),
        classes=[int(c) for c in post.getlist("classes") if str(c).strip().isdigit()],
        tiling=_on(post, "tiling"), tile_size=val("tile_size", 1024), tile_overlap=val("tile_overlap", 0.2),
        full_image_pass=_on(post, "full_image_pass"), rotation_passes=_on(post, "rotation_passes"),
        bands=[int(b) for b in bands],
        gsd_m=val("gsd_m", 0),
    )
