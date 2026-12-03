import uuid

from django.conf import settings
from django.db import models

from projects.models import Project


class MediaAsset(models.Model):
    IMAGE = "image"
    VIDEO = "video"
    KINDS = [(IMAGE, "Image"), (VIDEO, "Video")]

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    project = models.ForeignKey(Project, on_delete=models.CASCADE, related_name="assets")
    file = models.FileField(max_length=500)
    original_name = models.CharField(max_length=255)
    kind = models.CharField(max_length=10, choices=KINDS)
    ext = models.CharField(max_length=10)
    mime = models.CharField(max_length=100)
    size_bytes = models.BigIntegerField()
    sha256 = models.CharField(max_length=64, db_index=True, help_text="Hash of the file as uploaded (chain of custody).")
    width = models.PositiveIntegerField(null=True, blank=True)
    height = models.PositiveIntegerField(null=True, blank=True)
    duration_s = models.FloatField(null=True, blank=True)
    fps = models.FloatField(null=True, blank=True)
    frame_count = models.PositiveIntegerField(null=True, blank=True)
    metadata = models.JSONField(default=dict, blank=True, help_text="EXIF (incl. GPS) or ffprobe details.")
    notes = models.TextField(blank=True)
    tags = models.ManyToManyField("projects.Tag", blank=True, related_name="assets")
    uploaded_by = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.SET_NULL, null=True)
    uploaded_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-uploaded_at"]

    def __str__(self):
        return self.original_name

    @property
    def is_video(self):
        return self.kind == self.VIDEO

    @property
    def preview_rel(self) -> str:
        """JPEG preview for formats browsers can't show (TIFF), next to the original."""
        return f"{self.file.name}.preview.jpg"

    @property
    def has_preview(self) -> bool:
        return bool((self.metadata or {}).get("preview"))

    @property
    def browser_viewable(self) -> bool:
        return self.kind == self.IMAGE and self.ext not in ("tif", "tiff")

    @property
    def geo(self) -> dict | None:
        return (self.metadata or {}).get("geo")
