"""Panoramas from video frames (Feature 3b). No Django imports.

Pipeline (OpenCV's detailed stitching pipeline, as in its stitching_detailed.py sample):
  1. pick frames: every `interval_s` within a time range, drop blurry ones, cap at `max_frames`
  2. build "ignore" masks for feature matching: moving objects found by YOLO (people, vehicles)
     and fixed overlays such as watermarks or timestamps (edges that stay put while the camera moves)
  3. find features (SIFT/ORB) outside the masks and match them between frames
  4. keep the largest group of frames that match each other; estimate the camera for each frame
  5. bundle adjustment, wave correction, warp to the chosen projection
  6. exposure compensation, seam finding, blending; crop the ragged border
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from .detect import Cancelled
from .device import precision_kwargs

ProgressFn = Callable[[float, str], None]
CancelFn = Callable[[], bool]

JPEG_MAX_SIDE = 65000  # JPEG can't store more than 65535 px per side


class StitchFailed(Exception):
    """A stitch that could not be completed. `hint` tells the user what to try."""

    def __init__(self, message: str, hint: str = ""):
        super().__init__(message)
        self.hint = hint


@dataclass
class PanoramaParams:
    # frame choice
    start_s: float = 0.0
    end_s: float = 0.0  # 0 = end of the video
    interval_s: float = 1.0
    max_frames: int = 30
    blur_reject: float = 0.5  # drop frames sharper than less than this fraction of the median (0 = off)
    resize_long_edge: int = 1600  # 0 = original size
    # masks
    mask_objects: bool = True
    mask_classes: list[int] | None = None  # None = all classes the model knows
    mask_conf: float = 0.25
    mask_padding: float = 0.1
    mask_overlays: bool = True
    # stitcher
    stitch_mode: str = "panorama"  # panorama | scans
    features: str = "sift"  # sift | orb
    match_conf: float = 0.0  # 0 = automatic (0.3 for ORB, 0.65 for SIFT)
    conf_thresh: float = 1.0
    warp: str = "auto"  # auto | spherical | cylindrical | plane | fisheye | stereographic | mercator | transverseMercator | affine
    wave_correct: str = "horiz"  # horiz | vert | no
    seam: str = "gc_color"  # gc_color | gc_colorgrad | dp_color | dp_colorgrad | voronoi | no
    expos_comp: str = "gain_blocks"  # gain_blocks | gain | channels | channels_blocks | no
    blend: str = "multiband"  # multiband | feather | no
    blend_strength: float = 5.0
    registration_resol: float = 0.6  # megapixels
    seam_resol: float = 0.1  # megapixels
    max_output_mp: float = 40.0
    crop_borders: bool = True


@dataclass
class FrameInfo:
    n: int
    t: float
    frame_idx: int
    sharpness: float = 0.0
    status: str = "candidate"  # candidate | blurry | used | no_match
    masked_frac: float = 0.0


@dataclass
class PanoramaResult:
    image: np.ndarray | None = None
    frames: list[FrameInfo] = field(default_factory=list)
    width: int = 0
    height: int = 0
    cropped: bool = False
    crop_kept: float = 1.0
    output_scale: float = 1.0
    overlay_masked: float = 0.0
    warnings: list[str] = field(default_factory=list)
    seconds: float = 0.0


# ---------------------------------------------------------------- frame choice

def fit_long_edge(img: np.ndarray, long_edge: int) -> np.ndarray:
    if not long_edge:
        return img
    h, w = img.shape[:2]
    s = long_edge / max(h, w)
    return cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else img


def sample_video(path: Path, start_s: float, end_s: float, interval_s: float, long_edge: int,
                 cancelled: CancelFn | None = None, progress: ProgressFn | None = None
                 ) -> tuple[list[FrameInfo], list[np.ndarray]]:
    """Read one frame every `interval_s` between start and end. Reads sequentially (exact frames)."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise StitchFailed("Could not open the video.")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration = total / fps if total else 0
    end = end_s if end_s and (not duration or end_s < duration) else (duration or 1e9)
    if end <= start_s:
        raise StitchFailed("The end time must be after the start time.")
    wanted = []
    t = start_s
    while t <= end + 1e-6:
        wanted.append(int(round(t * fps)))
        t += interval_s
    wanted = sorted(set(i for i in wanted if not total or i < total))
    infos, images = [], []
    idx, w_i = 0, 0
    while w_i < len(wanted):
        ok = cap.grab()
        if not ok:
            break
        if idx == wanted[w_i]:
            ok, frame = cap.retrieve()
            if ok:
                infos.append(FrameInfo(n=len(infos) + 1, t=round(idx / fps, 3), frame_idx=idx))
                images.append(fit_long_edge(frame, long_edge))
            w_i += 1
            if cancelled and cancelled():
                cap.release()
                raise Cancelled()
            if progress:
                progress(0.15 * w_i / len(wanted), f"Reading frames ({w_i}/{len(wanted)})")
        idx += 1
    cap.release()
    return infos, images


def sharpness(img: np.ndarray) -> float:
    g = cv2.cvtColor(fit_long_edge(img, 640), cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(g, cv2.CV_64F).var())


def choose_frames(infos: list[FrameInfo], images: list[np.ndarray], blur_reject: float, max_frames: int) -> list[int]:
    """Mark blurry frames; return the indices of the frames to stitch (evenly spread, at most max_frames)."""
    for f, img in zip(infos, images):
        f.sharpness = round(sharpness(img), 1)
    if blur_reject > 0 and infos:
        med = float(np.median([f.sharpness for f in infos]))
        for f in infos:
            if f.sharpness < blur_reject * med:
                f.status = "blurry"
    keep = [i for i, f in enumerate(infos) if f.status == "candidate"]
    if len(keep) > max_frames:
        pick = np.linspace(0, len(keep) - 1, max_frames).round().astype(int)
        chosen = {keep[i] for i in pick}
        for i in keep:
            if i not in chosen:
                infos[i].status = "skipped"
        keep = sorted(chosen)
    return keep


# ---------------------------------------------------------------- masks

def overlay_mask(images: list[np.ndarray], min_frames: int = 5, persist: float = 0.7) -> np.ndarray | None:
    """Pixels that are edges in most frames while the camera moves: watermarks, timestamps, logos.

    Returns a uint8 mask (255 = keep, 0 = ignore) the size of the frames, or None if nothing found.
    """
    if len(images) < min_frames:
        return None
    h, w = images[0].shape[:2]
    if any(im.shape[:2] != (h, w) for im in images):
        return None
    small = [cv2.cvtColor(fit_long_edge(im, 640), cv2.COLOR_BGR2GRAY) for im in images]
    acc = np.zeros(small[0].shape, np.float32)
    for g in small:
        acc += cv2.Canny(g, 80, 160) > 0
    freq = acc / len(small)
    static = (freq >= persist).astype(np.uint8)
    if not static.any():
        return None
    # If most of a typical frame's edges never move, the camera barely moved: that's the scene, not an overlay.
    edges_per_frame = float(acc.sum()) / len(small)
    if static.sum() > 0.4 * edges_per_frame:
        return None
    static = cv2.dilate(static, np.ones((9, 9), np.uint8))
    keep = np.where(static > 0, 0, 255).astype(np.uint8)
    return cv2.resize(keep, (w, h), interpolation=cv2.INTER_NEAREST)


def object_masks(images: list[np.ndarray], weights: str, device: str, classes: list[int] | None, conf: float,
                 padding: float, imgsz: int = 640) -> list[np.ndarray]:
    """255 = usable for matching, 0 = a detected (probably moving) object, padded by `padding`."""
    from ultralytics import YOLO

    model = YOLO(weights)
    out = []
    for img in images:
        h, w = img.shape[:2]
        m = np.full((h, w), 255, np.uint8)
        r = model.predict(img, conf=conf, imgsz=imgsz, classes=classes, device=device, verbose=False,
                          **precision_kwargs(device))[0]
        if r.boxes is not None and len(r.boxes):
            for x1, y1, x2, y2 in r.boxes.xyxy.cpu().numpy():
                px, py = (x2 - x1) * padding, (y2 - y1) * padding
                cv2.rectangle(m, (int(max(0, x1 - px)), int(max(0, y1 - py))),
                              (int(min(w - 1, x2 + px)), int(min(h - 1, y2 + py))), 0, -1)
        out.append(m)
    return out


# ---------------------------------------------------------------- stitching

_WAVE = {"horiz": "WAVE_CORRECT_HORIZ", "vert": "WAVE_CORRECT_VERT"}
_EXPOS = {"gain_blocks": "ExposureCompensator_GAIN_BLOCKS", "gain": "ExposureCompensator_GAIN",
          "channels": "ExposureCompensator_CHANNELS", "channels_blocks": "ExposureCompensator_CHANNELS_BLOCKS",
          "no": "ExposureCompensator_NO"}


def _finder(name: str):
    if name == "orb":
        return cv2.ORB_create(nfeatures=3000)
    return cv2.SIFT_create(nfeatures=4000)


def _seam_finder(name: str):
    d = cv2.detail
    if name == "gc_color":
        return cv2.detail_GraphCutSeamFinder("COST_COLOR")
    if name == "gc_colorgrad":
        return cv2.detail_GraphCutSeamFinder("COST_COLOR_GRAD")
    if name == "dp_color":
        return cv2.detail_DpSeamFinder("COLOR")
    if name == "dp_colorgrad":
        return cv2.detail_DpSeamFinder("COLOR_GRAD")
    if name == "voronoi":
        return d.SeamFinder_createDefault(d.SeamFinder_VORONOI_SEAM)
    return d.SeamFinder_createDefault(d.SeamFinder_NO)


def _compensator(name: str):
    d = cv2.detail
    kind = getattr(d, _EXPOS[name])
    if kind == d.ExposureCompensator_CHANNELS:
        return cv2.detail_ChannelsCompensator(1)
    if kind == d.ExposureCompensator_CHANNELS_BLOCKS:
        return cv2.detail_BlocksChannelsCompensator(32, 32, 1)
    return d.ExposureCompensator_createDefault(kind)


def _get(m):
    return m.get() if isinstance(m, cv2.UMat) else m


def _scale_for(mp: float, shape) -> float:
    return min(1.0, math.sqrt(mp * 1e6 / (shape[0] * shape[1]))) if mp > 0 else 1.0


def stitch(images: list[np.ndarray], masks: list[np.ndarray | None], p: PanoramaParams,
           progress: ProgressFn | None = None, cancelled: CancelFn | None = None
           ) -> tuple[np.ndarray, np.ndarray, list[int], float]:
    """Stitch `images` (all the same size). Returns (panorama, valid-pixel mask, indices used, output scale)."""
    def step(frac, msg):
        if cancelled and cancelled():
            raise Cancelled()
        if progress:
            progress(frac, msg)

    scans = p.stitch_mode == "scans"
    warp_type = p.warp if p.warp != "auto" else ("affine" if scans else "spherical")
    match_conf = p.match_conf or (0.3 if p.features == "orb" else 0.65)
    shape = images[0].shape
    work_scale = _scale_for(p.registration_resol, shape)
    seam_scale = _scale_for(p.seam_resol, shape)
    seam_work_aspect = seam_scale / work_scale

    step(0.30, "Finding features")
    finder = _finder(p.features)
    features, seam_imgs = [], []
    for img, m in zip(images, masks):
        work = cv2.resize(img, None, fx=work_scale, fy=work_scale, interpolation=cv2.INTER_LINEAR_EXACT)
        wm = None if m is None else cv2.resize(m, (work.shape[1], work.shape[0]), interpolation=cv2.INTER_NEAREST)
        features.append(cv2.detail.computeImageFeatures2(finder, work, wm))
        seam_imgs.append(cv2.resize(img, None, fx=seam_scale, fy=seam_scale, interpolation=cv2.INTER_LINEAR_EXACT))

    step(0.38, "Matching frames")
    if scans:
        matcher = cv2.detail_AffineBestOf2NearestMatcher(False, False, match_conf)
    else:
        matcher = cv2.detail_BestOf2NearestMatcher(False, match_conf)
    pairwise = matcher.apply2(features)
    matcher.collectGarbage()

    idx = [int(np.asarray(i).ravel()[0]) for i in cv2.detail.leaveBiggestComponent(features, pairwise, p.conf_thresh)]
    if len(idx) < 2:
        raise StitchFailed(
            "No two frames overlapped enough to be joined.",
            "Use a shorter interval between frames, pick a stretch where the camera turns or slides steadily, "
            "or lower the confidence threshold.")
    seam_imgs = [seam_imgs[i] for i in idx]
    # leaveBiggestComponent can't shrink Python lists in place, so match the kept frames again.
    sub_feats = [features[i] for i in idx]
    sub_pairs = pairwise
    if len(idx) != len(features):
        sub_pairs = matcher.apply2(sub_feats)
        matcher.collectGarbage()

    step(0.45, "Estimating camera motion")
    estimator = cv2.detail_AffineBasedEstimator() if scans else cv2.detail_HomographyBasedEstimator()
    ok, cameras = estimator.apply(sub_feats, sub_pairs, None)
    if not ok:
        raise StitchFailed("Could not work out how the camera moved between frames.",
                           "Try 'scans' mode for straight-line camera movement, or SIFT features.")
    for cam in cameras:
        cam.R = cam.R.astype(np.float32)

    step(0.50, "Refining camera estimates")
    if scans:
        adjuster = cv2.detail_BundleAdjusterAffinePartial()
    else:
        adjuster = cv2.detail_BundleAdjusterRay()
    adjuster.setConfThresh(p.conf_thresh)
    refine = np.zeros((3, 3), np.uint8)
    refine[0, 0] = refine[0, 1] = refine[0, 2] = refine[1, 1] = refine[1, 2] = 1
    adjuster.setRefinementMask(refine)
    ok, cameras = adjuster.apply(sub_feats, sub_pairs, cameras)
    if not ok:
        raise StitchFailed("Refining the camera estimates failed.",
                           "Lower the confidence threshold, use fewer frames, or try another mode.")

    focals = sorted(c.focal for c in cameras)
    n = len(focals)
    warped_scale = focals[n // 2] if n % 2 else (focals[n // 2] + focals[n // 2 - 1]) / 2
    if not scans and p.wave_correct in _WAVE:
        rmats = cv2.detail.waveCorrect([np.copy(c.R) for c in cameras], getattr(cv2.detail, _WAVE[p.wave_correct]))
        for c, r in zip(cameras, rmats):
            c.R = r

    # sanity check at work scale: a runaway warp means the frames were mis-aligned
    probe = cv2.PyRotationWarper(warp_type, warped_scale)
    wh = (round(shape[1] * work_scale), round(shape[0] * work_scale))
    rois = [probe.warpRoi(wh, c.K().astype(np.float32), c.R) for c in cameras]
    dst = cv2.detail.resultRoi(corners=[r[0:2] for r in rois], sizes=[r[2:4] for r in rois])
    if dst[2] * dst[3] > 30 * len(cameras) * wh[0] * wh[1] or max(dst[2], dst[3]) > 60 * max(wh):
        raise StitchFailed(
            "The frames could not be aligned sensibly (the result would be hugely stretched).",
            "This usually means the camera moved forwards or the scene is full of moving people or vehicles. "
            "Pick a shorter time range where the camera pans, turn on object masking, or try a different projection.")
    # the opposite failure: the camera model collapsed and every frame shrank to a sliver
    if dst[2] < 0.6 * wh[0] or dst[3] < 0.6 * wh[1]:
        raise StitchFailed(
            f"The frames collapsed into a result smaller than a single frame ({dst[2]}×{dst[3]} against "
            f"{wh[0]}×{wh[1]} at working size), so the camera movement was not understood.",
            "If the camera moves along (a drone flying, a vehicle driving) rather than turning on the spot, "
            "use 'Camera sliding over a flat scene' (scans mode). Otherwise try another projection.")

    step(0.55, "Warping frames")
    warper = cv2.PyRotationWarper(warp_type, warped_scale * seam_work_aspect)
    corners, imgs_warped, masks_warped = [], [], []
    for img, cam in zip(seam_imgs, cameras):
        K = cam.K().astype(np.float32)
        K[0, 0] *= seam_work_aspect; K[0, 2] *= seam_work_aspect
        K[1, 1] *= seam_work_aspect; K[1, 2] *= seam_work_aspect
        corner, iw = warper.warp(img, K, cam.R, cv2.INTER_LINEAR, cv2.BORDER_REFLECT)
        _, mw = warper.warp(np.full(img.shape[:2], 255, np.uint8), K, cam.R, cv2.INTER_NEAREST, cv2.BORDER_CONSTANT)
        corners.append(corner)
        imgs_warped.append(iw)
        masks_warped.append(_get(mw))

    step(0.62, "Matching brightness")
    compensator = _compensator(p.expos_comp)
    compensator.feed(corners=corners, images=imgs_warped, masks=masks_warped)

    step(0.68, "Finding seams")
    seam_finder = _seam_finder(p.seam)
    seams = seam_finder.find([i.astype(np.float32) for i in imgs_warped], corners, masks_warped)
    seams = [_get(s) for s in seams]

    # compositing scale: full size, reduced if the result would exceed max_output_mp or JPEG's size limit
    full_shape = shape
    compose_scale = 1.0
    for _ in range(3):
        cwa = compose_scale / work_scale
        cw = cv2.PyRotationWarper(warp_type, warped_scale * cwa)
        sz = (round(full_shape[1] * compose_scale), round(full_shape[0] * compose_scale))
        rois = []
        for cam in cameras:
            K = cam.K().astype(np.float32)
            K[0, 0] *= cwa; K[0, 2] *= cwa; K[1, 1] *= cwa; K[1, 2] *= cwa
            rois.append(cw.warpRoi(sz, K, cam.R))
        dst = cv2.detail.resultRoi(corners=[r[0:2] for r in rois], sizes=[r[2:4] for r in rois])
        limit = p.max_output_mp * 1e6
        over = max(dst[2] * dst[3] / limit, max(dst[2], dst[3]) / JPEG_MAX_SIDE)
        if over <= 1.0:
            break
        compose_scale *= 0.97 / math.sqrt(over) if dst[2] * dst[3] > limit else 0.97 / over

    cwa = compose_scale / work_scale
    cw = cv2.PyRotationWarper(warp_type, warped_scale * cwa)
    blender = None
    total = len(cameras)
    for k, (i, cam) in enumerate(zip(idx, cameras)):
        step(0.72 + 0.23 * k / total, f"Blending frame {k + 1} of {total}")
        img = images[i]
        if abs(compose_scale - 1) > 1e-3:
            img = cv2.resize(img, None, fx=compose_scale, fy=compose_scale, interpolation=cv2.INTER_LINEAR_EXACT)
        K = cam.K().astype(np.float32)
        K[0, 0] *= cwa; K[0, 2] *= cwa; K[1, 1] *= cwa; K[1, 2] *= cwa
        corner, iw = cw.warp(img, K, cam.R, cv2.INTER_LINEAR, cv2.BORDER_REFLECT)
        _, mw = cw.warp(np.full(img.shape[:2], 255, np.uint8), K, cam.R, cv2.INTER_NEAREST, cv2.BORDER_CONSTANT)
        iw, mw = _get(iw), _get(mw)
        compensator.apply(k, corners[k], iw, mw)
        seam = cv2.resize(cv2.dilate(seams[k], None), (mw.shape[1], mw.shape[0]), interpolation=cv2.INTER_LINEAR_EXACT)
        mw = cv2.bitwise_and(seam, mw)
        if blender is None:
            width = math.sqrt(dst[2] * dst[3]) * p.blend_strength / 100
            if p.blend == "no" or width < 1:
                blender = cv2.detail.Blender_createDefault(cv2.detail.Blender_NO)
            elif p.blend == "feather":
                blender = cv2.detail_FeatherBlender()
                blender.setSharpness(1.0 / width)
            else:
                blender = cv2.detail_MultiBandBlender()
                blender.setNumBands(int(max(1, math.log(width) / math.log(2.0) - 1.0)))
            blender.prepare(dst)
        blender.feed(cv2.UMat(iw.astype(np.int16)), mw, corner)
    result, result_mask = blender.blend(None, None)
    result = np.clip(_get(result), 0, 255).astype(np.uint8)
    return result, _get(result_mask), idx, compose_scale


# ---------------------------------------------------------------- cropping

def largest_rectangle(mask: np.ndarray) -> tuple[int, int, int, int]:
    """Largest axis-aligned rectangle of non-zero pixels: (x, y, w, h). Histogram method, O(rows*cols)."""
    h, w = mask.shape
    heights = np.zeros(w, np.int32)
    best = (0, 0, 0, 0, 0)  # area, x, y, w, h
    filled = mask > 0
    for row in range(h):
        heights = np.where(filled[row], heights + 1, 0)
        stack: list[int] = []
        for col in range(w + 1):
            cur = heights[col] if col < w else 0
            while stack and heights[stack[-1]] >= cur:
                top = stack.pop()
                height = heights[top]
                left = stack[-1] + 1 if stack else 0
                area = height * (col - left)
                if area > best[0]:
                    best = (area, left, row - height + 1, col - left, height)
            stack.append(col)
    return best[1], best[2], best[3], best[4]


def crop_to_content(img: np.ndarray, mask: np.ndarray, work_side: int = 600) -> tuple[np.ndarray, float]:
    """Crop to the largest rectangle with no empty (black) border. Returns (image, fraction of area kept)."""
    h, w = mask.shape[:2]
    s = min(1.0, work_side / max(h, w))
    small = cv2.resize(mask, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_NEAREST)
    small = cv2.erode((small > 0).astype(np.uint8), np.ones((3, 3), np.uint8))  # stay clear of the ragged edge
    x, y, cw, ch = largest_rectangle(small)
    if cw * ch == 0:
        return img, 1.0
    x0, y0 = int(math.ceil(x / s)), int(math.ceil(y / s))
    x1, y1 = min(w, int((x + cw) / s)), min(h, int((y + ch) / s))
    out = img[y0:y1, x0:x1]
    return out, (out.shape[0] * out.shape[1]) / float(h * w)


# ---------------------------------------------------------------- the whole job

def make_panorama(infos: list[FrameInfo], images: list[np.ndarray], p: PanoramaParams, weights: str | None,
                  device: str, out_dir: Path, progress: ProgressFn | None = None,
                  cancelled: CancelFn | None = None) -> PanoramaResult:
    """Choose frames, mask, stitch, crop and save `panorama.jpg` plus one thumbnail per frame in `frames/`.

    Frame thumbnails show what the stitcher ignored (masked areas tinted red), and are saved even when the
    stitch fails, so the user can see why.
    """
    t0 = time.time()
    res = PanoramaResult(frames=infos)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "frames").mkdir(exist_ok=True)

    def step(frac, msg):
        if cancelled and cancelled():
            raise Cancelled()
        if progress:
            progress(frac, msg)

    if len(images) < 2:
        raise StitchFailed("Fewer than two frames to work with.", "Choose a longer time range or a shorter interval.")
    if any(im.shape[:2] != images[0].shape[:2] for im in images):
        images = [cv2.resize(im, (images[0].shape[1], images[0].shape[0]), interpolation=cv2.INTER_AREA)
                  for im in images]

    step(0.16, "Checking sharpness")
    keep = choose_frames(infos, images, p.blur_reject, p.max_frames)
    sel = [images[i] for i in keep]

    masks: list[np.ndarray | None] = [None] * len(sel)
    if p.mask_overlays:
        step(0.18, "Looking for watermarks and overlays")
        ov = overlay_mask(sel)
        if ov is not None:
            res.overlay_masked = round(float((ov == 0).mean()), 4)
            masks = [ov.copy() for _ in sel]
    if p.mask_objects and weights:
        step(0.20, "Masking moving objects")
        obj = object_masks(sel, weights, device, p.mask_classes, p.mask_conf, p.mask_padding)
        masks = [o if m is None else cv2.bitwise_and(m, o) for m, o in zip(masks, obj)]
    for i, m in zip(keep, masks):
        infos[i].masked_frac = round(float((m == 0).mean()), 3) if m is not None else 0.0

    _save_thumbs(out_dir / "frames", infos, images, dict(zip(keep, masks)))

    if len(sel) < 2:
        raise StitchFailed("Fewer than two sharp frames.", "Lower the blur filter or choose a different time range.")

    try:
        pano, pmask, used, scale = stitch(sel, masks, p, progress, cancelled)
    except cv2.error as exc:
        raise StitchFailed(f"OpenCV could not stitch these frames ({exc.err or 'error'}).",
                           "Try fewer frames, a different projection, or 'scans' mode.") from exc
    used_set = {keep[u] for u in used}
    for i in keep:
        infos[i].status = "used" if i in used_set else "no_match"

    step(0.96, "Cropping and saving")
    res.output_scale = round(scale, 3)
    if p.crop_borders:
        pano, kept = crop_to_content(pano, pmask)
        res.cropped, res.crop_kept = kept < 0.999, round(kept, 3)
    else:
        # keep the ragged edge but drop the empty canvas around it
        x, y, w, h = cv2.boundingRect((pmask > 0).astype(np.uint8))
        if w and h:
            pano = pano[y:y + h, x:x + w]
    if scale < 0.999:
        res.warnings.append(f"Reduced to {scale:.0%} of full resolution to stay under {p.max_output_mp:g} megapixels.")
    dropped = sum(1 for i in keep if infos[i].status == "no_match")
    if dropped:
        res.warnings.append(f"{dropped} frame{'s' if dropped != 1 else ''} did not match the others and "
                            f"{'were' if dropped != 1 else 'was'} left out.")
    cv2.imwrite(str(out_dir / "panorama.jpg"), pano, [cv2.IMWRITE_JPEG_QUALITY, 92])
    res.image = pano
    res.height, res.width = pano.shape[:2]
    res.seconds = round(time.time() - t0, 2)
    return res


def _save_thumbs(folder: Path, infos: list[FrameInfo], images: list[np.ndarray], masks: dict[int, np.ndarray | None]):
    for i, (f, img) in enumerate(zip(infos, images)):
        th = fit_long_edge(img, 320).copy()
        m = masks.get(i)
        if m is not None:
            ms = cv2.resize(m, (th.shape[1], th.shape[0]), interpolation=cv2.INTER_NEAREST) == 0
            red = np.zeros_like(th)
            red[:] = (40, 40, 220)
            th[ms] = cv2.addWeighted(th, 0.45, red, 0.55, 0)[ms]
        cv2.imwrite(str(folder / f"f{f.n:03d}.jpg"), th, [cv2.IMWRITE_JPEG_QUALITY, 80])
