from django.urls import path

from . import views

app_name = "jobs"
urlpatterns = [
    path("detect/<uuid:asset_pk>/", views.detect_create, name="detect-create"),
    path("<uuid:pk>/", views.job_detail, name="detail"),
    path("<uuid:pk>/output/<str:key>/", views.job_output, name="output"),
    path("<uuid:pk>/export.<str:fmt>", views.job_export, name="export"),
    path("<uuid:pk>/timeline/", views.timeline_recompute, name="timeline"),
    path("<uuid:pk>/timeline.<str:fmt>", views.timeline_export, name="timeline-export"),
    path("<uuid:pk>/thumb/<str:key>.jpg", views.job_thumb, name="thumb"),
    path("<uuid:pk>/cancel/", views.job_cancel, name="cancel"),
    path("<uuid:pk>/delete/", views.job_delete, name="delete"),
]
