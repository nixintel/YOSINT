import hashlib
import json
import uuid
from datetime import timedelta
from pathlib import Path

from django.conf import settings
from django.db import models
from django.utils import timezone

from mlmodels.models import MLModel
from projects.models import Project

STALE_AFTER = timedelta(seconds=30)  # no heartbeat for this long = the streams service isn't running it


class Camera(models.Model):
    """A live feed watched by the streams service. Credentials live in `username` + the encrypted `secrets`,
    never in `url`."""

    URL, SITE, USB = "url", "site", "usb"
    KINDS = [(URL, "Stream URL (RTSP / HTTP)"), (SITE, "YouTube / Twitch live stream"),
             (USB, "USB webcam on this server")]

    OBJECTS, MOTION = "objects", "motion"
    TRIGGERS = [(OBJECTS, "Objects the model recognises"), (MOTION, "Movement in a still scene")]
    MOTION_METHODS = [("mog2", "Background model (steady cameras)"),
                      ("framediff", "Frame difference (reacts faster, more sensitive to shake)")]

    STOPPED, CONNECTING, LIVE, OFFLINE, ERROR = "stopped", "connecting", "live", "offline", "error"
    STATES = [(STOPPED, "Stopped"), (CONNECTING, "Connecting"), (LIVE, "Live"), (OFFLINE, "Channel offline"),
              (ERROR, "Error")]

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    project = models.ForeignKey(Project, on_delete=models.CASCADE, related_name="cameras")
    name = models.CharField(max_length=200)
    kind = models.CharField(max_length=20, choices=KINDS, default=URL)
    url = models.CharField(max_length=1000, help_text="Stream URL without credentials, the YouTube/Twitch page, or "
                                                      "a webcam device (/dev/videoN).")
    username = models.CharField(max_length=200, blank=True)
    secrets = models.TextField(blank=True, help_text="Encrypted JSON: password, query token, headers.")

    trigger = models.CharField(max_length=10, choices=TRIGGERS, default=OBJECTS)
    motion_method = models.CharField(max_length=10, choices=MOTION_METHODS, default="mog2")
    motion_area_pct = models.FloatField(default=0.5, help_text="Smallest moving area that counts, % of the zone.")
    motion_still_s = models.PositiveIntegerField(default=10, help_text="Re-arm after this many still seconds.")
    motion_require_object = models.BooleanField(
        default=False, help_text="Motion alerts only when the model also sees one of the chosen classes.")
    model = models.ForeignKey(MLModel, on_delete=models.SET_NULL, null=True, blank=True, related_name="cameras")
    classes = models.JSONField(default=list, blank=True, help_text="Class ids that raise an alert (empty = any).")
    conf = models.FloatField(default=0.4)
    imgsz = models.PositiveIntegerField(default=640)
    sample_fps = models.FloatField(default=2.0, help_text="Frames analysed per second.")
    zone = models.JSONField(null=True, blank=True, help_text="[left, top, right, bottom] fractions, or null.")
    min_hits = models.PositiveSmallIntegerField(default=3)
    window = models.PositiveSmallIntegerField(default=5)
    cooldown_s = models.PositiveIntegerField(default=60)
    pre_s = models.PositiveSmallIntegerField(default=5)
    post_s = models.PositiveSmallIntegerField(default=5)
    enabled = models.BooleanField(default=False)

    # written by the streams service
    state = models.CharField(max_length=12, choices=STATES, default=STOPPED)
    last_error = models.CharField(max_length=500, blank=True)
    last_seen = models.DateTimeField(null=True, blank=True, help_text="Last heartbeat from the streams service.")
    last_frame_at = models.DateTimeField(null=True, blank=True)
    fps_in = models.FloatField(default=0.0)
    fps_analysed = models.FloatField(default=0.0)
    frame_width = models.PositiveIntegerField(null=True, blank=True)
    frame_height = models.PositiveIntegerField(null=True, blank=True)

    created_by = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.SET_NULL, null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ["name"]

    def __str__(self):
        return self.name

    # --- files

    @property
    def output_dir(self) -> Path:
        return Path(settings.MEDIA_ROOT) / "cameras" / str(self.project_id) / str(self.id)

    @property
    def preview_path(self) -> Path:
        return self.output_dir / "latest.jpg"

    # --- secrets

    def get_secrets(self) -> dict:
        from core.crypto import decrypt

        return decrypt(self.secrets)

    def set_secrets(self, data: dict) -> None:
        from core.crypto import encrypt

        self.secrets = encrypt(data)

    def secret_flags(self) -> dict:
        """Which secrets are saved, without revealing them. Unreadable secrets count as missing."""
        from core.crypto import SecretError

        try:
            s = self.get_secrets()
        except SecretError:
            return {"has_password": False, "has_token": False, "has_headers": False, "secrets_unreadable": True}
        return {"has_password": bool(s.get("password")), "has_token": bool(s.get("query")),
                "has_headers": bool(s.get("headers")), "secrets_unreadable": False}

    def connect_url(self, secrets: dict | None = None) -> str:
        """The URL with credentials, for ffmpeg only. Never log, store or render it."""
        from vision.probe import with_credentials

        s = self.get_secrets() if secrets is None else secrets
        return with_credentials(self.url, self.username, s.get("password", ""), s.get("query", ""))

    # --- runtime

    def config_hash(self) -> str:
        """Changes whenever a setting the running process depends on changes, so the supervisor restarts it."""
        fields = {k: getattr(self, k) for k in ("kind", "url", "username", "secrets", "model_id", "classes", "conf",
                                                 "imgsz", "sample_fps", "zone", "min_hits", "window", "cooldown_s",
                                                 "pre_s", "post_s", "trigger", "motion_method", "motion_area_pct",
                                                 "motion_still_s", "motion_require_object")}
        fields["model_sha"] = self.model.sha256 if self.model_id and self.model else ""
        if self.kind == self.SITE:  # an updated yt-dlp restarts YouTube/Twitch cameras onto it
            from vision.ytdlp import desired_version

            fields["ytdlp"] = desired_version()
        return hashlib.sha256(json.dumps(fields, sort_keys=True, default=str).encode()).hexdigest()[:16]

    @property
    def is_stale(self) -> bool:
        return not self.last_seen or timezone.now() - self.last_seen > STALE_AFTER

    @property
    def display_state(self) -> str:
        """What the UI shows: the reported state, unless the streams service has gone quiet."""
        if not self.enabled:
            return "disabled"
        if self.is_stale:
            return "waiting"
        return self.state

    @property
    def display_state_label(self) -> str:
        return {"disabled": "Disabled", "waiting": "Waiting for the streams service"}.get(
            self.display_state, self.get_state_display())

    @property
    def is_motion(self) -> bool:
        return self.trigger == self.MOTION

    @property
    def needs_model(self) -> bool:
        """Object alerts need a model; motion alerts only if they use one (labels or 'also must see')."""
        return not self.is_motion or self.model_id is not None

    @property
    def site_name(self) -> str:
        """'YouTube' / 'Twitch' for a site camera, else ''."""
        from vision.sites import site_of

        return site_of(self.url) if self.kind == self.SITE else ""

    @property
    def class_labels(self) -> list[str]:
        names = (self.model.class_names if self.model_id and self.model else {}) or {}
        return [str(names.get(str(c), c)) for c in self.classes]

    @property
    def zone_or_full(self) -> list[float]:
        return list(self.zone) if self.zone else [0.0, 0.0, 1.0, 1.0]


class CameraEvent(models.Model):
    """One alert: a target class was seen. Snapshot, annotated snapshot and clip live in output_dir."""

    RECORDING, READY, FAILED, NONE = "recording", "ready", "failed", "none"
    CLIP_STATUSES = [(RECORDING, "Recording"), (READY, "Ready"), (FAILED, "Failed"), (NONE, "No clip")]

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    camera = models.ForeignKey(Camera, on_delete=models.CASCADE, related_name="events")
    project = models.ForeignKey(Project, on_delete=models.CASCADE, related_name="camera_events")
    started_at = models.DateTimeField(db_index=True)
    class_names = models.JSONField(default=list)
    max_conf = models.FloatField(default=0.0)
    detections = models.JSONField(default=list, help_text="Boxes in the alert frame.")
    frame_width = models.PositiveIntegerField(default=0)
    frame_height = models.PositiveIntegerField(default=0)
    snapshot = models.CharField(max_length=100, blank=True)
    annotated = models.CharField(max_length=100, blank=True)
    clip = models.CharField(max_length=100, blank=True)
    clip_status = models.CharField(max_length=10, choices=CLIP_STATUSES, default=NONE)
    clip_error = models.CharField(max_length=500, blank=True)
    acknowledged_by = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.SET_NULL, null=True, blank=True,
                                        related_name="+")
    acknowledged_at = models.DateTimeField(null=True, blank=True)
    notes = models.TextField(blank=True)
    tags = models.ManyToManyField("projects.Tag", blank=True, related_name="camera_events")

    class Meta:
        ordering = ["-started_at"]
        indexes = [models.Index(fields=["project", "acknowledged_at"], name="cameras_cam_project_7f3b1e_idx"),
                   models.Index(fields=["camera", "-started_at"], name="cameras_cam_camera__d2a8c4_idx")]

    def __str__(self):
        return f"{', '.join(self.class_names)} on {self.camera} at {self.started_at:%Y-%m-%d %H:%M:%S}"

    @property
    def output_dir(self) -> Path:
        return Path(settings.MEDIA_ROOT) / "cameras" / str(self.project_id) / str(self.camera_id) / "events" / str(self.id)

    @property
    def file_names(self) -> set[str]:
        return {n for n in (self.snapshot, self.annotated, self.clip) if n}

    @property
    def is_acknowledged(self) -> bool:
        return self.acknowledged_at is not None
