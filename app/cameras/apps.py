from django.apps import AppConfig


class CamerasConfig(AppConfig):
    name = "cameras"

    def ready(self):
        from . import signals  # noqa: F401
