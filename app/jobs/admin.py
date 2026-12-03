from django.contrib import admin

from .models import Job


@admin.register(Job)
class JobAdmin(admin.ModelAdmin):
    list_display = ("id", "type", "status", "project", "asset", "device", "created_by", "created_at")
    list_filter = ("type", "status", "device")
    readonly_fields = ("params", "model_snapshot", "result", "error")
