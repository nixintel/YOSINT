from django.contrib import admin

from .models import Camera, CameraEvent


@admin.register(Camera)
class CameraAdmin(admin.ModelAdmin):
    list_display = ("name", "project", "enabled", "state", "last_seen", "fps_in", "fps_analysed")
    list_filter = ("enabled", "state")
    # never show the encrypted secrets or let them be edited raw
    exclude = ("secrets",)
    readonly_fields = ("state", "last_error", "last_seen", "last_frame_at", "fps_in", "fps_analysed",
                       "frame_width", "frame_height")


@admin.register(CameraEvent)
class CameraEventAdmin(admin.ModelAdmin):
    list_display = ("started_at", "camera", "project", "max_conf", "clip_status", "acknowledged_at")
    list_filter = ("clip_status",)
    readonly_fields = ("detections",)
