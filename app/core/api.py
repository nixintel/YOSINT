from django.core.exceptions import PermissionDenied
from ninja import Router

from .status import system_status
from .tasks import worker_info

router = Router()


@router.get("/status")
def status(request):
    return system_status()


@router.post("/benchmark")
def benchmark(request):
    if not request.user.is_staff:
        raise PermissionDenied
    worker_info.delay(benchmark=True)
    return {"queued": True}
