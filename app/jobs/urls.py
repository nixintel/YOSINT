from django.urls import path

from . import views

app_name = "jobs"
urlpatterns = [
    path("detect/<uuid:asset_pk>/", views.detect_create, name="detect-create"),
    path("keyframes/<uuid:asset_pk>/", views.keyframes_create, name="keyframes-create"),
    path("panorama/<uuid:asset_pk>/", views.panorama_create, name="panorama-create"),
    path("<uuid:pk>/stitch/", views.panorama_from_keyframes, name="panorama-from-keyframes"),
    path("<uuid:pk>/save-as-image/", views.panorama_save_asset, name="panorama-save-asset"),
    path("satellite/<uuid:asset_pk>/", views.satellite_create, name="satellite-create"),
    path("satellite/batch/<uuid:project_pk>/", views.satellite_batch, name="satellite-batch"),
    path("batch/<uuid:batch>/", views.satellite_batch_detail, name="batch"),
    path("<uuid:pk>/detections.geojson", views.satellite_geojson, name="geojson"),
    path("<uuid:pk>/cutouts.zip", views.satellite_crops_zip, name="cutouts-zip"),
    path("batch/<uuid:batch>/cutouts.zip", views.batch_crops_zip, name="batch-cutouts-zip"),
    path("<uuid:pk>/file/<path:path>", views.job_file, name="file"),
    path("<uuid:pk>/keyframes.zip", views.keyframes_zip, name="keyframes-zip"),
    path("crop/<int:crop_id>/similar/", views.crop_similar, name="crop-similar"),
    path("<uuid:pk>/", views.job_detail, name="detail"),
    path("<uuid:pk>/output/<str:key>/", views.job_output, name="output"),
    path("<uuid:pk>/export.<str:fmt>", views.job_export, name="export"),
    path("<uuid:pk>/timeline/", views.timeline_recompute, name="timeline"),
    path("<uuid:pk>/timeline.<str:fmt>", views.timeline_export, name="timeline-export"),
    path("<uuid:pk>/thumb/<str:key>.jpg", views.job_thumb, name="thumb"),
    path("<uuid:pk>/cancel/", views.job_cancel, name="cancel"),
    path("<uuid:pk>/delete/", views.job_delete, name="delete"),
]
