from django.core.exceptions import ValidationError
from django.core.validators import MaxValueValidator, MinValueValidator
from django.db import models

from .constants import SUPPORTED_IMAGE_EXTS, SUPPORTED_VIDEO_EXTS


def _parse_exts(value: str) -> list[str]:
    return sorted({e.strip().lower().lstrip(".") for e in value.split(",") if e.strip()})


class SiteSettings(models.Model):
    """Singleton (pk=1) holding global limits and job defaults. Edited by staff."""

    allow_signup = models.BooleanField(default=False, help_text="Let anyone create an account from the login page.")
    allow_user_model_uploads = models.BooleanField(
        default=False,
        help_text="Let non-staff users upload .pt models. .pt files are Python pickles and can run code when loaded: "
        "only enable this if you trust your users.",
    )
    max_upload_mb = models.PositiveIntegerField(default=1024, validators=[MinValueValidator(1)])
    max_video_seconds = models.PositiveIntegerField(
        default=300,
        validators=[MinValueValidator(1), MaxValueValidator(6 * 3600)],
        help_text="Default 300 s (5 min). Suggest 120 for weak VMs, 900-1800 for GPU servers.",
    )
    max_satellite_images = models.PositiveIntegerField(default=5, validators=[MinValueValidator(1), MaxValueValidator(50)])
    max_image_megapixels = models.PositiveIntegerField(
        default=400, validators=[MinValueValidator(1), MaxValueValidator(2000)],
        help_text="Large enough for big satellite scenes; protects against decompression bombs.",
    )
    image_extensions = models.CharField(max_length=200, default=",".join(SUPPORTED_IMAGE_EXTS))
    video_extensions = models.CharField(max_length=200, default=",".join(SUPPORTED_VIDEO_EXTS))
    allow_url_import = models.BooleanField(
        "Allow adding videos from links", default=False,
        help_text="Let project editors add videos from a link (X, TikTok, Telegram, Instagram, YouTube and the other "
        "sites yt-dlp supports). The server then downloads from the links they enter (public sites only, never "
        "this server's own network), so only enable this if you trust your users.",
    )
    allow_cameras = models.BooleanField(
        default=False,
        help_text="Let project editors connect live camera feeds. The server then opens connections to the URLs "
        "they enter, so only enable this if you trust your users.",
    )
    allow_usb_cameras = models.BooleanField(
        default=False,
        help_text="Let staff connect webcams plugged into this server (Linux: run ./setup.sh --usb first). On "
        "Windows/macOS, use tools/webcam-relay instead: that webcam is an ordinary RTSP camera.",
    )
    max_cameras = models.PositiveIntegerField(
        default=2, validators=[MinValueValidator(1), MaxValueValidator(64)],
        help_text="Cameras that can run at once on this server. Each one runs YOLO continuously: 1-2 for a CPU-only "
        "VM, more with a GPU.",
    )
    camera_retention_days = models.PositiveIntegerField(
        default=30, validators=[MaxValueValidator(3650)],
        help_text="Alerts (and their snapshots and clips) older than this are deleted. 0 = keep forever.",
    )
    job_defaults = models.JSONField(default=dict, blank=True, help_text="Per-workflow parameter defaults.")
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        verbose_name = "global settings"
        verbose_name_plural = "global settings"

    def __str__(self):
        return "Global settings"

    def clean(self):
        for field, supported in (("image_extensions", SUPPORTED_IMAGE_EXTS), ("video_extensions", SUPPORTED_VIDEO_EXTS)):
            exts = _parse_exts(getattr(self, field))
            bad = [e for e in exts if e not in supported]
            if bad:
                raise ValidationError({field: f"Unsupported: {', '.join(bad)}. Supported: {', '.join(supported)}"})
            if not exts:
                raise ValidationError({field: "At least one extension is required."})
            setattr(self, field, ",".join(exts))

    def save(self, *args, **kwargs):
        self.pk = 1
        super().save(*args, **kwargs)

    @classmethod
    def load(cls) -> "SiteSettings":
        obj, _ = cls.objects.get_or_create(pk=1)
        return obj

    @property
    def image_ext_list(self) -> list[str]:
        return _parse_exts(self.image_extensions)

    @property
    def video_ext_list(self) -> list[str]:
        return _parse_exts(self.video_extensions)

    @property
    def accept_attr(self) -> str:
        return ",".join(f".{e}" for e in self.image_ext_list + self.video_ext_list)
