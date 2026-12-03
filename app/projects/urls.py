from django.urls import path

from . import views

app_name = "projects"
urlpatterns = [
    path("", views.project_list, name="list"),
    path("new/", views.project_create, name="create"),
    path("<uuid:pk>/", views.project_detail, name="detail"),
    path("<uuid:pk>/edit/", views.project_edit, name="edit"),
    path("<uuid:pk>/delete/", views.project_delete, name="delete"),
    path("<uuid:pk>/members/add/", views.member_add, name="member-add"),
    path("<uuid:pk>/members/<int:member_id>/remove/", views.member_remove, name="member-remove"),
    path("<uuid:pk>/tags/apply/", views.tags_apply, name="tags-apply"),
    path("<uuid:pk>/notes/", views.notes_save, name="notes"),
    path("<uuid:pk>/tags/<int:tag_id>/rename/", views.tag_rename, name="tag-rename"),
    path("<uuid:pk>/tags/<int:tag_id>/delete/", views.tag_delete, name="tag-delete"),
    path("<uuid:pk>/export/", views.export_create, name="export"),
]
