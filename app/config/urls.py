from django.contrib import admin
from django.urls import include, path

from projects import views as projects_views

from .api import api

urlpatterns = [
    path("admin/", admin.site.urls),
    path("api/", api.urls),
    path("accounts/", include("accounts.urls")),
    path("settings/", include("sitesettings.urls")),
    path("assets/", include("assets.urls")),
    path("jobs/", include("jobs.urls")),
    path("cameras/", include("cameras.urls")),
    path("models/", include("mlmodels.urls")),
    path("projects/", include("projects.urls")),
    path("search/", projects_views.search_view, name="search"),
    path("", include("core.urls")),
]
