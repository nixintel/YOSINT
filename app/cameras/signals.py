import shutil

from django.db.models.signals import post_delete
from django.dispatch import receiver

from .models import Camera, CameraEvent


@receiver(post_delete, sender=Camera)
def _remove_camera_files(sender, instance: Camera, **kwargs):
    shutil.rmtree(instance.output_dir, ignore_errors=True)


@receiver(post_delete, sender=CameraEvent)
def _remove_event_files(sender, instance: CameraEvent, **kwargs):
    shutil.rmtree(instance.output_dir, ignore_errors=True)
