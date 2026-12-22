from django.core.exceptions import PermissionDenied
from ninja import NinjaAPI
from ninja.security import django_auth

from assets.api import router as assets_router
from cameras.api import router as cameras_router
from core.api import router as core_router
from jobs.api import router as jobs_router
from projects.api import router as projects_router
from projects.search_api import router as search_router

api = NinjaAPI(
    title="YOSINT API",
    version="0.1.0",
    description="Self-hosted YOLO OSINT toolkit. Session-authenticated; log in through the web UI first.",
    auth=django_auth,
)
api.add_router("/system", core_router, tags=["system"])
api.add_router("/projects", projects_router, tags=["projects"])
api.add_router("/search", search_router, tags=["search"])
api.add_router("/", assets_router, tags=["assets"])
api.add_router("/", jobs_router, tags=["jobs"])
api.add_router("/", cameras_router, tags=["cameras"])


@api.exception_handler(PermissionDenied)
def _permission_denied(request, exc):
    return api.create_response(request, {"detail": str(exc) or "Permission denied"}, status=403)
