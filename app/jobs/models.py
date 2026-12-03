import uuid
from pathlib import Path

from django.conf import settings
from django.db import models

from assets.models import MediaAsset
from mlmodels.models import MLModel
from projects.models import Project


class Job(models.Model):
    DETECT = "detect"
    TYPES = [(DETECT, "Object detection")]

    QUEUED, RUNNING, CANCELLING = "queued", "running", "cancelling"
    DONE, FAILED, CANCELLED = "done", "failed", "cancelled"
    STATUSES = [(QUEUED, "Queued"), (RUNNING, "Running"), (CANCELLING, "Cancelling"),
                (DONE, "Done"), (FAILED, "Failed"), (CANCELLED, "Cancelled")]
    ACTIVE = (QUEUED, RUNNING, CANCELLING)

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    project = models.ForeignKey(Project, on_delete=models.CASCADE, related_name="jobs")
    asset = models.ForeignKey(MediaAsset, on_delete=models.CASCADE, related_name="jobs", null=True, blank=True)
    model = models.ForeignKey(MLModel, on_delete=models.SET_NULL, null=True, blank=True, related_name="jobs")
    type = models.CharField(max_length=20, choices=TYPES)
    status = models.CharField(max_length=12, choices=STATUSES, default=QUEUED, db_index=True)
    progress = models.FloatField(default=0.0)
    message = models.CharField(max_length=255, blank=True)
    params = models.JSONField(default=dict, help_text="Frozen snapshot of the settings used (reproducibility).")
    model_snapshot = models.JSONField(default=dict, help_text="Model name + sha256 at run time.")
    result = models.JSONField(default=dict, blank=True)
    device = models.CharField(max_length=20, blank=True)
    error = models.TextField(blank=True)
    celery_id = models.CharField(max_length=64, blank=True)
    created_by = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.SET_NULL, null=True)
    created_at = models.DateTimeField(auto_now_add=True)
    started_at = models.DateTimeField(null=True, blank=True)
    finished_at = models.DateTimeField(null=True, blank=True)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self):
        return f"{self.get_type_display()} · {self.asset or self.project}"

    @property
    def is_active(self) -> bool:
        return self.status in self.ACTIVE

    @property
    def output_rel(self) -> Path:
        return Path("outputs") / str(self.project_id) / str(self.id)

    @property
    def output_dir(self) -> Path:
        return Path(settings.MEDIA_ROOT) / self.output_rel

    @property
    def duration_s(self):
        if self.started_at and self.finished_at:
            return (self.finished_at - self.started_at).total_seconds()
        return None


class Detection(models.Model):
    job = models.ForeignKey(Job, on_delete=models.CASCADE, related_name="detections")
    frame_idx = models.PositiveIntegerField(default=0)
    t_s = models.FloatField(null=True, blank=True, help_text="Seconds into the video (null for images).")
    class_id = models.PositiveIntegerField()
    class_name = models.CharField(max_length=100, db_index=True)
    conf = models.FloatField()
    x1 = models.FloatField()
    y1 = models.FloatField()
    x2 = models.FloatField()
    y2 = models.FloatField()
    track_id = models.IntegerField(null=True, blank=True)

    class Meta:
        ordering = ["frame_idx", "id"]
        indexes = [models.Index(fields=["job", "frame_idx"]), models.Index(fields=["job", "track_id"])]
