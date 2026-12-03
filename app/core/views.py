from django.contrib import messages
from django.contrib.admin.views.decorators import staff_member_required
from django.contrib.auth.decorators import login_required
from django.shortcuts import redirect, render
from django.views.decorators.http import require_POST

from .status import system_status
from .tasks import worker_info


@login_required
def home(request):
    return redirect("projects:list")


@login_required
def status(request):
    return render(request, "core/status.html", {"status": system_status()})


@staff_member_required
@require_POST
def rerun_benchmark(request):
    worker_info.delay(benchmark=True)
    messages.info(request, "Benchmark queued. Refresh in a few seconds.")
    return redirect("status")
