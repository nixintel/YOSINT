from django.conf import settings


def site_settings(request):
    return {"YOSINT_VERSION": settings.YOSINT_VERSION}
