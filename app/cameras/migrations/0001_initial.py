import uuid

import django.db.models.deletion
from django.conf import settings
from django.db import migrations, models


class Migration(migrations.Migration):

    initial = True

    dependencies = [
        migrations.swappable_dependency(settings.AUTH_USER_MODEL),
        ("mlmodels", "0001_initial"),
        ("projects", "0002_tag"),
    ]

    operations = [
        migrations.CreateModel(
            name="Camera",
            fields=[
                ("id", models.UUIDField(default=uuid.uuid4, editable=False, primary_key=True, serialize=False)),
                ("name", models.CharField(max_length=200)),
                ("kind", models.CharField(choices=[("url", "Stream URL (RTSP / HTTP)")], default="url", max_length=20)),
                ("url", models.CharField(help_text="Stream URL without credentials.", max_length=1000)),
                ("username", models.CharField(blank=True, max_length=200)),
                ("secrets", models.TextField(blank=True, help_text="Encrypted JSON: password, query token, headers.")),
                ("classes", models.JSONField(blank=True, default=list, help_text="Class ids that raise an alert (empty = any).")),
                ("conf", models.FloatField(default=0.4)),
                ("imgsz", models.PositiveIntegerField(default=640)),
                ("sample_fps", models.FloatField(default=2.0, help_text="Frames analysed per second.")),
                ("zone", models.JSONField(blank=True, help_text="[left, top, right, bottom] fractions, or null.", null=True)),
                ("min_hits", models.PositiveSmallIntegerField(default=3)),
                ("window", models.PositiveSmallIntegerField(default=5)),
                ("cooldown_s", models.PositiveIntegerField(default=60)),
                ("pre_s", models.PositiveSmallIntegerField(default=5)),
                ("post_s", models.PositiveSmallIntegerField(default=5)),
                ("enabled", models.BooleanField(default=False)),
                ("state", models.CharField(choices=[("stopped", "Stopped"), ("connecting", "Connecting"), ("live", "Live"), ("error", "Error")], default="stopped", max_length=12)),
                ("last_error", models.CharField(blank=True, max_length=500)),
                ("last_seen", models.DateTimeField(blank=True, help_text="Last heartbeat from the streams service.", null=True)),
                ("last_frame_at", models.DateTimeField(blank=True, null=True)),
                ("fps_in", models.FloatField(default=0.0)),
                ("fps_analysed", models.FloatField(default=0.0)),
                ("frame_width", models.PositiveIntegerField(blank=True, null=True)),
                ("frame_height", models.PositiveIntegerField(blank=True, null=True)),
                ("created_at", models.DateTimeField(auto_now_add=True)),
                ("updated_at", models.DateTimeField(auto_now=True)),
                ("created_by", models.ForeignKey(blank=True, null=True, on_delete=django.db.models.deletion.SET_NULL, to=settings.AUTH_USER_MODEL)),
                ("model", models.ForeignKey(blank=True, null=True, on_delete=django.db.models.deletion.SET_NULL, related_name="cameras", to="mlmodels.mlmodel")),
                ("project", models.ForeignKey(on_delete=django.db.models.deletion.CASCADE, related_name="cameras", to="projects.project")),
            ],
            options={"ordering": ["name"]},
        ),
        migrations.CreateModel(
            name="CameraEvent",
            fields=[
                ("id", models.UUIDField(default=uuid.uuid4, editable=False, primary_key=True, serialize=False)),
                ("started_at", models.DateTimeField(db_index=True)),
                ("class_names", models.JSONField(default=list)),
                ("max_conf", models.FloatField(default=0.0)),
                ("detections", models.JSONField(default=list, help_text="Boxes in the alert frame.")),
                ("frame_width", models.PositiveIntegerField(default=0)),
                ("frame_height", models.PositiveIntegerField(default=0)),
                ("snapshot", models.CharField(blank=True, max_length=100)),
                ("annotated", models.CharField(blank=True, max_length=100)),
                ("clip", models.CharField(blank=True, max_length=100)),
                ("clip_status", models.CharField(choices=[("recording", "Recording"), ("ready", "Ready"), ("failed", "Failed"), ("none", "No clip")], default="none", max_length=10)),
                ("clip_error", models.CharField(blank=True, max_length=500)),
                ("acknowledged_at", models.DateTimeField(blank=True, null=True)),
                ("notes", models.TextField(blank=True)),
                ("acknowledged_by", models.ForeignKey(blank=True, null=True, on_delete=django.db.models.deletion.SET_NULL, related_name="+", to=settings.AUTH_USER_MODEL)),
                ("camera", models.ForeignKey(on_delete=django.db.models.deletion.CASCADE, related_name="events", to="cameras.camera")),
                ("project", models.ForeignKey(on_delete=django.db.models.deletion.CASCADE, related_name="camera_events", to="projects.project")),
                ("tags", models.ManyToManyField(blank=True, related_name="camera_events", to="projects.tag")),
            ],
            options={
                "ordering": ["-started_at"],
                "indexes": [
                    models.Index(fields=["project", "acknowledged_at"], name="cameras_cam_project_7f3b1e_idx"),
                    models.Index(fields=["camera", "-started_at"], name="cameras_cam_camera__d2a8c4_idx"),
                ],
            },
        ),
    ]
