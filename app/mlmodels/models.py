import uuid
from pathlib import Path

from django.conf import settings
from django.db import models
from django.db.models import Q


class MLModel(models.Model):
    """A YOLO weights file. Bundled models live in the worker image; uploaded ones on /data/models."""

    PENDING, READY, FAILED = "pending", "ready", "failed"
    STATUSES = [(PENDING, "Checking"), (READY, "Ready"), (FAILED, "Failed")]
    GLOBAL, USER = "global", "user"
    SCOPES = [(GLOBAL, "Everyone"), (USER, "Only the uploader")]
    TASKS = [("detect", "Detect"), ("segment", "Segment"), ("obb", "Oriented boxes (OBB)"),
             ("classify", "Classify"), ("pose", "Pose"), ("", "Unknown")]

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    name = models.CharField(max_length=200)
    description = models.TextField(blank=True)
    bundled_name = models.CharField(max_length=100, blank=True, help_text="Set for weights shipped in the worker image.")
    file = models.FileField(max_length=500, blank=True)
    original_name = models.CharField(max_length=255, blank=True)
    sha256 = models.CharField(max_length=64, blank=True)
    size_bytes = models.BigIntegerField(default=0)
    task = models.CharField(max_length=20, choices=TASKS, blank=True)
    class_names = models.JSONField(default=dict, blank=True, help_text="{class_id: name} read from the weights.")
    status = models.CharField(max_length=10, choices=STATUSES, default=PENDING)
    error = models.TextField(blank=True)
    scope = models.CharField(max_length=10, choices=SCOPES, default=GLOBAL)
    owner = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.CASCADE, null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-bundled_name", "name"]
        constraints = [
            models.UniqueConstraint(fields=["bundled_name"], condition=~Q(bundled_name=""), name="uniq_bundled_model")
        ]

    def __str__(self):
        return self.name

    @property
    def is_bundled(self) -> bool:
        return bool(self.bundled_name)

    def worker_path(self) -> str:
        """Path to the weights as seen from the worker container."""
        if self.bundled_name:
            from vision.weights import bundled

            return str(bundled(self.bundled_name))
        return str(Path(settings.MEDIA_ROOT) / self.file.name)

    def class_choices(self) -> list[tuple[int, str]]:
        return sorted(((int(k), v) for k, v in (self.class_names or {}).items()), key=lambda kv: kv[0])

    @classmethod
    def visible_to(cls, user):
        qs = cls.objects.filter(status=cls.READY)
        if user.is_staff:
            return qs.filter(Q(scope=cls.GLOBAL) | Q(owner=user) | Q(scope=cls.USER))
        return qs.filter(Q(scope=cls.GLOBAL) | Q(owner=user))

    @classmethod
    def default_for(cls, task: str):
        names = {"detect": "yolo26n.pt", "obb": "yolo26n-obb.pt"}
        return cls.objects.filter(bundled_name=names.get(task, ""), status=cls.READY).first()
