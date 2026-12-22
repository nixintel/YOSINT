from django.urls import path

from . import views

app_name = "cameras"
urlpatterns = [
    path("new/<uuid:project_pk>/", views.camera_create, name="create"),
    path("test/<uuid:project_pk>/", views.connection_test, name="test"),
    path("ytdlp/check/", views.ytdlp_check, name="ytdlp-check"),
    path("ytdlp/update/", views.ytdlp_update, name="ytdlp-update"),
    path("alerts/", views.alerts, name="alerts-all"),
    path("alerts/seen/", views.alerts_ack_all, name="alerts-ack-all-global"),
    path("alerts/<uuid:project_pk>/", views.alerts, name="alerts"),
    path("alerts/<uuid:project_pk>/seen/", views.alerts_ack_all, name="alerts-ack-all"),
    path("alert/<uuid:pk>/", views.event_detail, name="event"),
    path("alert/<uuid:pk>/seen/", views.event_ack, name="event-ack"),
    path("alert/<uuid:pk>/delete/", views.event_delete, name="event-delete"),
    path("alert/<uuid:pk>/file/<str:name>", views.event_file, name="event-file"),
    path("<uuid:pk>/", views.camera_detail, name="detail"),
    path("<uuid:pk>/edit/", views.camera_edit, name="edit"),
    path("<uuid:pk>/status/", views.camera_status, name="status"),
    path("<uuid:pk>/toggle/", views.camera_toggle, name="toggle"),
    path("<uuid:pk>/delete/", views.camera_delete, name="delete"),
    path("<uuid:pk>/preview.jpg", views.camera_preview, name="preview"),
]
