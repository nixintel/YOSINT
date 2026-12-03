from django.urls import path

from . import views

urlpatterns = [
    path("", views.home, name="home"),
    path("status/", views.status, name="status"),
    path("status/benchmark/", views.rerun_benchmark, name="status-benchmark"),
]
