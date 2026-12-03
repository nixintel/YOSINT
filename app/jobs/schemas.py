"""Job parameter schemas: one definition used by the UI forms, the API and the global defaults."""

from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

IMGSZ_MIN, IMGSZ_MAX, IMGSZ_STEP = 320, 1280, 32


def round2(v: float) -> float:
    return round(float(v), 2)


def snap_imgsz(v: int) -> int:
    """YOLO needs multiples of 32: snap to the nearest one inside the allowed range."""
    snapped = int(round(v / IMGSZ_STEP) * IMGSZ_STEP)
    return min(max(snapped, IMGSZ_MIN), IMGSZ_MAX)


class DetectKeyframes(BaseModel):
    """Keyframes picked during a video detection run (one pass over the video for both)."""

    model_config = ConfigDict(extra="forbid")

    min_conf: float = Field(0.5, ge=0, le=1, description="Only objects at least this confident make keyframes.")
    zone_left: float = Field(0.0, ge=0, le=1, description="Watch zone, as fractions of the frame (0-1).")
    zone_top: float = Field(0.0, ge=0, le=1)
    zone_right: float = Field(1.0, ge=0, le=1)
    zone_bottom: float = Field(1.0, ge=0, le=1)
    cooldown_s: float = Field(3.0, ge=0, le=3600, description="An object (or class, without tracking) must be out "
                                                              "of view this long before it triggers again (s).")
    max_keyframes: int = Field(500, ge=1, le=5000)
    dedupe_hamming: int = Field(6, ge=0, le=32, description="Skip near-identical frames (0 = off).")
    save_annotated: bool = True
    save_crops: bool = True
    crop_padding: float = Field(0.1, ge=0, le=1)
    group_similar: bool = Field(False, description="Group cut-outs that look alike (saves cut-outs automatically).")
    similarity_threshold: float = Field(0.55, ge=0, le=1)

    @field_validator("min_conf", "crop_padding", "similarity_threshold", "cooldown_s", mode="after")
    @classmethod
    def _r2(cls, v):
        return round2(v)

    @field_validator("zone_left", "zone_top", "zone_right", "zone_bottom", mode="after")
    @classmethod
    def _r3(cls, v):
        return round(float(v), 3)

    @model_validator(mode="after")
    def _zone(self):
        if self.zone_right - self.zone_left < 0.01 or self.zone_bottom - self.zone_top < 0.01:
            raise ValueError("Watch zone: right must be greater than left, and bottom greater than top.")
        return self

    @property
    def zone(self) -> tuple[float, float, float, float]:
        return (self.zone_left, self.zone_top, self.zone_right, self.zone_bottom)


class DetectParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_id: UUID | None = Field(None, description="MLModel id; empty = the default COCO model (yolo26n.pt).")
    conf: float = Field(0.25, ge=0, le=1, description="Minimum confidence, 0-1, 2 decimal places.")
    imgsz: int = Field(640, ge=IMGSZ_MIN, le=IMGSZ_MAX, description="Inference size in px (multiple of 32).")
    classes: list[int] = Field(default_factory=list, description="Class ids to keep; empty = all classes.")
    vid_stride: int = Field(1, ge=1, le=30, description="Analyse every Nth video frame.")
    track: bool = Field(True, description="Track objects across video frames (gives IDs for the timeline).")
    tracker: Literal["bytetrack", "botsort"] = "bytetrack"
    keyframes: DetectKeyframes | None = Field(None, description="Videos: also save keyframes in the same pass. "
                                                                "Empty = detection only.")

    @field_validator("conf", mode="after")
    @classmethod
    def _conf(cls, v):
        return round2(v)

    @field_validator("imgsz", mode="after")
    @classmethod
    def _imgsz(cls, v):
        return snap_imgsz(v)


def detect_keyframe_defaults() -> DetectKeyframes:
    """Keyframe options for a combined run, taken from the global keyframe defaults where they overlap."""
    kf = keyframe_defaults()
    return DetectKeyframes(min_conf=kf.conf, zone_left=kf.zone_left, zone_top=kf.zone_top, zone_right=kf.zone_right,
                           zone_bottom=kf.zone_bottom, cooldown_s=kf.cooldown_s, max_keyframes=kf.max_keyframes,
                           dedupe_hamming=kf.dedupe_hamming, save_annotated=kf.save_annotated,
                           crop_padding=kf.crop_padding, group_similar=kf.group_similar,
                           similarity_threshold=kf.similarity_threshold)


def detect_defaults() -> DetectParams:
    """Factory defaults overlaid with the admin's global defaults."""
    from sitesettings.models import SiteSettings

    stored = (SiteSettings.load().job_defaults or {}).get("detect", {})
    try:
        return DetectParams(**stored)
    except ValidationError:
        return DetectParams()


def errors_text(exc: ValidationError) -> str:
    return "; ".join(f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in exc.errors())


class TimelineParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    merge_gap_s: float = Field(1.0, ge=0, le=30, description="Gaps shorter than this (s) count as still visible.")
    min_duration_s: float = Field(0.5, ge=0, le=60, description="Hide objects visible for less than this (s).")
    stitch: bool = Field(True, description="Join tracks that the tracker split (e.g. after occlusion).")
    stitch_gap_s: float = Field(1.5, ge=0, le=30, description="Max time between two tracks to join them (s).")
    stitch_dist: float = Field(0.10, ge=0, le=1, description="Max jump between tracks, as a fraction of the frame diagonal.")

    @field_validator("merge_gap_s", "min_duration_s", "stitch_gap_s", "stitch_dist", mode="after")
    @classmethod
    def _round(cls, v):
        return round2(v)


def timeline_defaults() -> TimelineParams:
    from sitesettings.models import SiteSettings

    stored = (SiteSettings.load().job_defaults or {}).get("timeline", {})
    try:
        return TimelineParams(**stored)
    except ValidationError:
        return TimelineParams()


class KeyframeParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_id: UUID | None = Field(None, description="Detection model; empty = yolo26n.pt (COCO).")
    conf: float = Field(0.5, ge=0, le=1)
    imgsz: int = Field(640, ge=IMGSZ_MIN, le=IMGSZ_MAX)
    zone_left: float = Field(0.0, ge=0, le=1, description="Watch zone, as fractions of the frame (0-1).")
    zone_top: float = Field(0.0, ge=0, le=1)
    zone_right: float = Field(1.0, ge=0, le=1)
    zone_bottom: float = Field(1.0, ge=0, le=1)
    use_motion: bool = Field(True, description="Only run YOLO when something moves inside the watch zone.")
    motion_method: Literal["mog2", "framediff"] = "mog2"
    min_motion_area: int = Field(500, ge=0, le=5_000_000, description="Smallest moving blob that counts (px²).")
    check_every_n: int = Field(2, ge=1, le=120, description="Check every Nth frame.")
    cooldown_s: float = Field(3.0, ge=0, le=3600, description="Min seconds between keyframes for the same class.")
    classes: list[int] = Field(default_factory=list, description="Only these class ids; empty = all.")
    max_keyframes: int = Field(500, ge=1, le=5000)
    dedupe_hamming: int = Field(6, ge=0, le=32, description="Skip near-identical frames (0 = off).")
    save_annotated: bool = True
    save_crops: bool = False
    crop_padding: float = Field(0.1, ge=0, le=1)
    group_similar: bool = Field(False, description="Group crops that look alike (saves crops automatically).")
    similarity_threshold: float = Field(0.55, ge=0, le=1)

    @field_validator("conf", "crop_padding", "similarity_threshold", "cooldown_s", mode="after")
    @classmethod
    def _r2(cls, v):
        return round2(v)

    @field_validator("zone_left", "zone_top", "zone_right", "zone_bottom", mode="after")
    @classmethod
    def _r3(cls, v):
        return round(float(v), 3)

    @field_validator("imgsz", mode="after")
    @classmethod
    def _imgsz(cls, v):
        return snap_imgsz(v)

    @model_validator(mode="after")
    def _zone(self):
        if self.zone_right - self.zone_left < 0.01 or self.zone_bottom - self.zone_top < 0.01:
            raise ValueError("Watch zone: right must be greater than left, and bottom greater than top.")
        return self

    @property
    def zone(self) -> tuple[float, float, float, float]:
        return (self.zone_left, self.zone_top, self.zone_right, self.zone_bottom)


def keyframe_defaults() -> KeyframeParams:
    from sitesettings.models import SiteSettings

    stored = (SiteSettings.load().job_defaults or {}).get("keyframes", {})
    try:
        return KeyframeParams(**stored)
    except ValidationError:
        return KeyframeParams()


# COCO ids of things that usually move: person, bicycle, car, motorcycle, bus, truck
MOVING_COCO = [0, 1, 2, 3, 5, 7]


class PanoramaParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # where the frames come from
    source: Literal["video", "keyframes"] = "video"
    keyframe_job_id: UUID | None = Field(None, description="Keyframes run to take frames from (source=keyframes).")
    keyframes: list[int] = Field(default_factory=list, description="Keyframe numbers to stitch (source=keyframes).")
    start_s: float = Field(0.0, ge=0, le=86400, description="Start of the stretch to use (s).")
    end_s: float = Field(0.0, ge=0, le=86400, description="End of the stretch (s); 0 = end of the video.")
    interval_s: float = Field(1.0, ge=0.05, le=60, description="Take one frame every this many seconds.")
    max_frames: int = Field(30, ge=2, le=100, description="Use at most this many frames (spread evenly).")
    blur_reject: float = Field(0.5, ge=0, le=1, description="Drop frames less sharp than this fraction of the median (0 = off).")
    resize_long_edge: int = Field(1600, ge=0, le=4096, description="Shrink frames to this long edge first (0 = original).")
    # what to ignore when matching frames
    model_id: UUID | None = Field(None, description="Detection model used to mask moving objects; empty = yolo26n.pt.")
    mask_objects: bool = Field(True, description="Ignore detected objects (people, vehicles) when matching frames.")
    mask_classes: list[int] = Field(default_factory=lambda: list(MOVING_COCO),
                                    description="Classes to ignore; empty = everything the model detects.")
    mask_conf: float = Field(0.25, ge=0, le=1)
    mask_padding: float = Field(0.1, ge=0, le=1)
    mask_overlays: bool = Field(True, description="Ignore fixed overlays: watermarks, timestamps, logos.")
    # stitcher
    stitch_mode: Literal["panorama", "scans"] = Field(
        "panorama", description="panorama = camera turns on the spot; scans = camera slides over a flat scene (drone).")
    features: Literal["sift", "orb"] = "sift"
    match_conf: float = Field(0.0, ge=0, le=1, description="Feature match strictness; 0 = automatic.")
    conf_thresh: float = Field(1.0, ge=0.1, le=3, description="How sure the stitcher must be to include a frame.")
    warp: Literal["auto", "spherical", "cylindrical", "plane", "fisheye", "stereographic", "mercator",
                  "transverseMercator", "affine"] = "auto"
    wave_correct: Literal["horiz", "vert", "no"] = "horiz"
    seam: Literal["gc_color", "gc_colorgrad", "dp_color", "dp_colorgrad", "voronoi", "no"] = "gc_color"
    expos_comp: Literal["gain_blocks", "gain", "channels", "channels_blocks", "no"] = "gain_blocks"
    blend: Literal["multiband", "feather", "no"] = "multiband"
    blend_strength: float = Field(5.0, ge=0, le=100)
    registration_resol: float = Field(0.6, ge=0.1, le=3, description="Megapixels used to find and match features.")
    seam_resol: float = Field(0.1, ge=0.02, le=1, description="Megapixels used to place seams.")
    max_output_mp: float = Field(40.0, ge=1, le=200, description="Shrink the result if it would be bigger than this.")
    crop_borders: bool = Field(True, description="Crop the ragged black border.")

    @field_validator("start_s", "end_s", "interval_s", "blur_reject", "mask_conf", "mask_padding", "match_conf",
                     "conf_thresh", "blend_strength", "registration_resol", "seam_resol", "max_output_mp", mode="after")
    @classmethod
    def _r2(cls, v):
        return round2(v)

    @field_validator("keyframes", mode="after")
    @classmethod
    def _kf(cls, v):
        return sorted(set(v))

    @model_validator(mode="after")
    def _check(self):
        if self.end_s and self.end_s <= self.start_s:
            raise ValueError("End time must be after the start time (or 0 for the end of the video).")
        if self.source == "keyframes" and (not self.keyframe_job_id or len(self.keyframes) < 2):
            raise ValueError("Choose at least two keyframes to stitch.")
        return self


def panorama_defaults() -> PanoramaParams:
    from sitesettings.models import SiteSettings

    stored = (SiteSettings.load().job_defaults or {}).get("panorama", {})
    try:
        return PanoramaParams(**stored)
    except ValidationError:
        return PanoramaParams()


WARP_CHOICES = [
    ("auto", "Automatic (spherical; affine for scans)"), ("spherical", "Spherical"),
    ("cylindrical", "Cylindrical (wide horizontal pans)"), ("plane", "Flat (narrow pans, building fronts)"),
    ("fisheye", "Fisheye"), ("stereographic", "Stereographic"), ("mercator", "Mercator"),
    ("transverseMercator", "Transverse Mercator (tall vertical pans)"), ("affine", "Affine (scans)"),
]


SAT_IMGSZ_MAX = 2048


class SatelliteParams(BaseModel):
    """Tiled detection on a large image (satellite/aerial scene, big panorama). One run per image."""

    model_config = ConfigDict(extra="forbid")

    model_id: UUID | None = Field(None, description="OBB or detection model; empty = yolo26n-obb.pt (DOTA classes).")
    conf: float = Field(0.25, ge=0, le=1, description="Minimum confidence, 0-1.")
    iou: float = Field(0.5, ge=0.1, le=0.95, description="Overlap at which two detections count as the same object.")
    imgsz: int = Field(1024, ge=IMGSZ_MIN, le=SAT_IMGSZ_MAX, description="Inference size in px (multiple of 32).")
    classes: list[int] = Field(default_factory=list, description="Class ids to keep; empty = all.")
    tiling: bool = Field(True, description="Cut the image into overlapping tiles and detect at full resolution.")
    tile_size: int = Field(1024, ge=256, le=4096, description="Tile edge in px (multiple of 32).")
    tile_overlap: float = Field(0.2, ge=0, le=0.5, description="Fraction shared between neighbouring tiles.")
    full_image_pass: bool = Field(True, description="Also detect on the whole image (finds very large objects).")
    rotation_passes: bool = Field(False, description="Also analyse the image turned 90°, 180° and 270° and merge "
                                  "(finds objects the model is unsure about at one angle; ~4× the time).")
    bands: list[int] = Field(default_factory=list, description="Raster bands for R,G,B (1-based); empty = 1,2,3.")
    gsd_m: float = Field(0.0, ge=0, le=1000, description="Metres per pixel for files without georeferencing (0 = unknown).")

    @field_validator("conf", "iou", "tile_overlap", mode="after")
    @classmethod
    def _r2(cls, v):
        return round2(v)

    @field_validator("gsd_m", mode="after")
    @classmethod
    def _gsd(cls, v):
        return round(float(v), 4)

    @field_validator("imgsz", "tile_size", mode="after")
    @classmethod
    def _snap(cls, v, info):
        hi = SAT_IMGSZ_MAX if info.field_name == "imgsz" else 4096
        lo = IMGSZ_MIN if info.field_name == "imgsz" else 256
        return min(max(int(round(v / IMGSZ_STEP) * IMGSZ_STEP), lo), hi)

    @field_validator("bands", mode="after")
    @classmethod
    def _bands(cls, v):
        if v and (len(v) not in (1, 3) or any(b < 1 or b > 64 for b in v)):
            raise ValueError("Bands: give one band (grey) or three (red, green, blue), numbered from 1.")
        return v


def satellite_defaults() -> SatelliteParams:
    from sitesettings.models import SiteSettings

    stored = (SiteSettings.load().job_defaults or {}).get("satellite", {})
    try:
        return SatelliteParams(**stored)
    except ValidationError:
        return SatelliteParams()


class ExportParams(BaseModel):
    """What goes into a project export ZIP."""

    model_config = ConfigDict(extra="forbid")

    include_originals: bool = Field(True, description="The uploaded files themselves (re-hashed on export).")
    include_runs: bool = Field(True, description="Finished analysis runs: settings, detections, timelines.")
    include_media: bool = Field(True, description="Annotated images/videos, keyframes, cut-outs and panoramas.")
    include_labels: bool = Field(True, description="YOLO-format label files, ready for training.")
    tag: str = Field("", max_length=64, description="Only files and runs with this tag (a run also counts if its "
                                                    "file has the tag). Empty = everything.")

    @field_validator("tag", mode="after")
    @classmethod
    def _tag(cls, v):
        return " ".join(v.split())
