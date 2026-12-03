from django.contrib import admin

from .models import MediaAsset


@admin.register(MediaAsset)
class MediaAssetAdmin(admin.ModelAdmin):
    list_display = ("original_name", "project", "kind", "size_bytes", "uploaded_by", "uploaded_at")
    list_filter = ("kind", "ext")
    search_fields = ("original_name", "sha256", "notes")
    readonly_fields = ("sha256", "metadata")
