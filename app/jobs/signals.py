import shutil

from django.db.models.signals import post_delete
from django.dispatch import receiver

from .models import Job


@receiver(post_delete, sender=Job)
def _remove_outputs(sender, instance: Job, **kwargs):
    shutil.rmtree(instance.output_dir, ignore_errors=True)
