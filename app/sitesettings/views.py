from django.contrib import messages
from django.contrib.admin.views.decorators import staff_member_required
from django.shortcuts import redirect, render

from .forms import SiteSettingsForm
from .models import SiteSettings


@staff_member_required
def edit(request):
    obj = SiteSettings.load()
    if request.method == "POST":
        if "reset" in request.POST:
            SiteSettings.objects.filter(pk=1).delete()
            SiteSettings.load()
            messages.success(request, "Settings reset to factory defaults.")
            return redirect("sitesettings:edit")
        form = SiteSettingsForm(request.POST, instance=obj)
        if form.is_valid():
            form.save()
            messages.success(request, "Settings saved.")
            return redirect("sitesettings:edit")
    else:
        form = SiteSettingsForm(instance=obj)
    return render(request, "sitesettings/form.html", {"form": form})
