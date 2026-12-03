from django.contrib import admin

from .models import MLModel


@admin.register(MLModel)
class MLModelAdmin(admin.ModelAdmin):
    list_display = ("name", "task", "status", "scope", "owner", "created_at")
    list_filter = ("task", "status", "scope")
    readonly_fields = ("sha256", "class_names", "bundled_name")
