from django.contrib.auth import login
from django.contrib.auth.forms import UserCreationForm
from django.http import Http404
from django.shortcuts import redirect, render

from sitesettings.models import SiteSettings


def signup(request):
    if not SiteSettings.load().allow_signup:
        raise Http404("Self sign-up is disabled. Ask an administrator for an account.")
    if request.method == "POST":
        form = UserCreationForm(request.POST)
        if form.is_valid():
            user = form.save()
            login(request, user)
            return redirect("projects:list")
    else:
        form = UserCreationForm()
    return render(request, "accounts/signup.html", {"form": form})
