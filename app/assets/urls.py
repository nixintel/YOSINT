from django.urls import path

from . import views

app_name = "assets"
urlpatterns = [
    path("upload/<uuid:project_pk>/", views.upload, name="upload"),
    path("from-url/<uuid:project_pk>/", views.upload_url, name="upload-url"),
    path("<uuid:pk>/", views.asset_detail, name="detail"),
    path("<uuid:pk>/file/", views.asset_file, name="file"),
    path("<uuid:pk>/preview.jpg", views.asset_preview, name="preview"),
    path("<uuid:pk>/delete/", views.asset_delete, name="delete"),
]
