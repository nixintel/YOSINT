from django.urls import path

from . import views

app_name = "mlmodels"
urlpatterns = [
    path("", views.model_list, name="list"),
    path("<uuid:pk>/delete/", views.model_delete, name="delete"),
]
