"""Job parameter schemas: one definition used by the UI forms, the API and the global defaults."""

from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

IMGSZ_MIN, IMGSZ_MAX, IMGSZ_STEP = 320, 1280, 32


def round2(v: float) -> float:
    return round(float(v), 2)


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
        snapped = int(round(v / IMGSZ_STEP) * IMGSZ_STEP)
        return min(max(snapped, IMGSZ_MIN), IMGSZ_MAX)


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
