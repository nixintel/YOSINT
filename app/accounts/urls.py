from django.contrib.auth import views as auth_views
from django.urls import path

from sitesettings.models import SiteSettings

from . import views


class LoginView(auth_views.LoginView):
    def get_context_data(self, **kwargs):
        ctx = super().get_context_data(**kwargs)
        ctx["allow_signup"] = SiteSettings.load().allow_signup
        return ctx


urlpatterns = [
    path("login/", LoginView.as_view(), name="login"),
    path("logout/", auth_views.LogoutView.as_view(), name="logout"),
    path("signup/", views.signup, name="signup"),
    path("password/", auth_views.PasswordChangeView.as_view(success_url="/"), name="password_change"),
]
