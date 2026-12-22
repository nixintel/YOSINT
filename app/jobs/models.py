import uuid
from pathlib import Path

from django.conf import settings
from django.db import models
from pgvector.django import VectorField

from assets.models import MediaAsset
from mlmodels.models import MLModel
from projects.models import Project


class Job(models.Model):
    DETECT = "detect"
    KEYFRAMES = "keyframes"
    PANORAMA = "panorama"
    SATELLITE = "satellite"
    EXPORT = "export"
    FETCH = "fetch"
    TYPES = [(DETECT, "Object detection"), (KEYFRAMES, "Keyframe extraction"), (PANORAMA, "Panorama"),
             (SATELLITE, "Satellite / large image"), (EXPORT, "Project export"), (FETCH, "Download from URL")]
    NOT_ANALYSIS = (EXPORT, FETCH)  # project-level jobs: no detections, not "analysis runs"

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
    batch = models.UUIDField(null=True, blank=True, db_index=True,
                             help_text="Runs started together on several images share this id.")
    notes = models.TextField(blank=True)
    tags = models.ManyToManyField("projects.Tag", blank=True, related_name="jobs")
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
    # satellite / large-image runs: rotated outline, map position and real-world size
    polygon = models.JSONField(null=True, blank=True, help_text="4 corners [[x, y], ...] in image pixels.")
    angle = models.FloatField(null=True, blank=True, help_text="Rotation of the box in degrees.")
    lon = models.FloatField(null=True, blank=True)
    lat = models.FloatField(null=True, blank=True)
    geo_polygon = models.JSONField(null=True, blank=True, help_text="4 corners [[lon, lat], ...] (WGS84).")
    length_m = models.FloatField(null=True, blank=True)
    width_m = models.FloatField(null=True, blank=True)
    tags = models.ManyToManyField("projects.Tag", blank=True, related_name="detections")

    class Meta:
        ordering = ["frame_idx", "id"]
        indexes = [models.Index(fields=["job", "frame_idx"]), models.Index(fields=["job", "track_id"])]


class TrackedObject(models.Model):
    """One object on a video's timeline: one or more raw tracker IDs stitched together."""

    job = models.ForeignKey(Job, on_delete=models.CASCADE, related_name="tracked_objects")
    object_id = models.PositiveIntegerField(help_text="1-based, in order of first appearance.")
    class_id = models.PositiveIntegerField()
    class_name = models.CharField(max_length=100, db_index=True)
    start_t = models.FloatField()
    end_t = models.FloatField()
    duration_s = models.FloatField(help_text="Total visible time (sum of segments).")
    segments = models.JSONField(default=list, help_text="[[start, end], ...] visible intervals in seconds.")
    max_conf = models.FloatField()
    n_detections = models.PositiveIntegerField()
    raw_track_ids = models.JSONField(default=list)
    best = models.JSONField(default=dict, help_text="Best detection: track_id, frame_idx, t, bbox, conf.")
    notes = models.TextField(blank=True)

    class Meta:
        ordering = ["object_id"]
        constraints = [models.UniqueConstraint(fields=["job", "object_id"], name="uniq_job_object")]

    def __str__(self):
        return f"#{self.object_id} {self.class_name}"

    @property
    def thumb_key(self) -> str:
        tid = (self.best or {}).get("track_id")
        return f"t{tid}" if tid is not None else f"c{self.class_id}"


class Keyframe(models.Model):
    job = models.ForeignKey(Job, on_delete=models.CASCADE, related_name="keyframes")
    number = models.PositiveIntegerField()
    frame_idx = models.PositiveIntegerField()
    t_s = models.FloatField()
    image = models.CharField(max_length=200, help_text="Path relative to the job's output folder.")
    annotated = models.CharField(max_length=200, blank=True)
    motion_area = models.PositiveIntegerField(default=0)
    classes = models.JSONField(default=list, help_text="Class names visible in this keyframe.")
    n_detections = models.PositiveIntegerField(default=0)
    notes = models.TextField(blank=True)
    tags = models.ManyToManyField("projects.Tag", blank=True, related_name="keyframes")

    class Meta:
        ordering = ["number"]
        constraints = [models.UniqueConstraint(fields=["job", "number"], name="uniq_job_keyframe")]

    def __str__(self):
        return f"Keyframe {self.number} @ {self.t_s:.1f}s"


class CropGroup(models.Model):
    """Crops of the same class that look alike (e.g. the same red van seen several times)."""

    job = models.ForeignKey(Job, on_delete=models.CASCADE, related_name="crop_groups")
    number = models.PositiveIntegerField(help_text="1 = largest group.")
    class_name = models.CharField(max_length=100)
    size = models.PositiveIntegerField(default=0)
    cover = models.ForeignKey("Crop", on_delete=models.SET_NULL, null=True, blank=True, related_name="+")
    label = models.CharField(max_length=200, blank=True)
    notes = models.TextField(blank=True)
    tags = models.ManyToManyField("projects.Tag", blank=True, related_name="crop_groups")

    class Meta:
        ordering = ["number"]

    def __str__(self):
        return self.label or f"Group {self.number} ({self.class_name})"


class Crop(models.Model):
    """One detected object in a keyframe. `image` is empty when crops were not saved."""

    job = models.ForeignKey(Job, on_delete=models.CASCADE, related_name="crops")
    keyframe = models.ForeignKey(Keyframe, on_delete=models.CASCADE, related_name="crops")
    class_id = models.PositiveIntegerField()
    class_name = models.CharField(max_length=100, db_index=True)
    conf = models.FloatField()
    bbox = models.JSONField(default=list)
    track_id = models.IntegerField(null=True, blank=True, help_text="Tracker ID (combined detection runs).")
    image = models.CharField(max_length=200, blank=True)
    embedding = VectorField(null=True, blank=True, help_text="L2-normalised appearance embedding.")
    group = models.ForeignKey(CropGroup, on_delete=models.SET_NULL, null=True, blank=True, related_name="crops")
    notes = models.TextField(blank=True)

    class Meta:
        ordering = ["keyframe__number", "id"]

    def __str__(self):
        return f"{self.class_name} {self.conf:.2f} in {self.keyframe}"


class Panorama(models.Model):
    """The stitched image of a finished panorama job."""

    job = models.OneToOneField(Job, on_delete=models.CASCADE, related_name="panorama")
    image = models.CharField(max_length=200, help_text="Path relative to the job's output folder.")
    width = models.PositiveIntegerField()
    height = models.PositiveIntegerField()
    n_frames = models.PositiveIntegerField(help_text="Frames that ended up in the panorama.")
    saved_asset = models.ForeignKey(MediaAsset, on_delete=models.SET_NULL, null=True, blank=True, related_name="+",
                                    help_text="Copy added to the project's files, if any.")
    notes = models.TextField(blank=True)

    def __str__(self):
        return f"Panorama {self.width}x{self.height} ({self.job_id})"
