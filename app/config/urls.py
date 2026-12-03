from django.contrib import admin
from django.urls import include, path

from .api import api

urlpatterns = [
    path("admin/", admin.site.urls),
    path("api/", api.urls),
    path("accounts/", include("accounts.urls")),
    path("settings/", include("sitesettings.urls")),
    path("assets/", include("assets.urls")),
    path("jobs/", include("jobs.urls")),
    path("models/", include("mlmodels.urls")),
    path("projects/", include("projects.urls")),
    path("", include("core.urls")),
]
