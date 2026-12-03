import uuid

from django.conf import settings
from django.db import models


class Project(models.Model):
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    owner = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.CASCADE, related_name="owned_projects")
    name = models.CharField(max_length=200)
    description = models.TextField(blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ["-updated_at"]

    def __str__(self):
        return self.name

    def role_for(self, user) -> str | None:
        if not user.is_authenticated:
            return None
        if self.owner_id == user.id:
            return "owner"
        m = self.members.filter(user=user).first()
        return m.role if m else None

    def can_edit(self, user) -> bool:
        return self.role_for(user) in ("owner", ProjectMember.EDITOR)


class ProjectMember(models.Model):
    VIEWER = "viewer"
    EDITOR = "editor"
    ROLES = [(VIEWER, "Viewer"), (EDITOR, "Editor")]

    project = models.ForeignKey(Project, on_delete=models.CASCADE, related_name="members")
    user = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.CASCADE, related_name="project_memberships")
    role = models.CharField(max_length=10, choices=ROLES, default=VIEWER)
    added_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        constraints = [models.UniqueConstraint(fields=["project", "user"], name="uniq_project_member")]

    def __str__(self):
        return f"{self.user} ({self.role}) in {self.project}"
