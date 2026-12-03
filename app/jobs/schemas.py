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


class DetectParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_id: UUID | None = Field(None, description="MLModel id; empty = the default COCO model (yolo26n.pt).")
    conf: float = Field(0.25, ge=0, le=1, description="Minimum confidence, 0-1, 2 decimal places.")
    imgsz: int = Field(640, ge=IMGSZ_MIN, le=IMGSZ_MAX, description="Inference size in px (multiple of 32).")
    classes: list[int] = Field(default_factory=list, description="Class ids to keep; empty = all classes.")
    vid_stride: int = Field(1, ge=1, le=30, description="Analyse every Nth video frame.")
    track: bool = Field(True, description="Track objects across video frames (gives IDs for the timeline).")
    tracker: Literal["bytetrack", "botsort"] = "bytetrack"

    @field_validator("conf", mode="after")
    @classmethod
    def _conf(cls, v):
        return round2(v)

    @field_validator("imgsz", mode="after")
    @classmethod
    def _imgsz(cls, v):
        return snap_imgsz(v)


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
