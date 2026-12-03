import os

from django.contrib.auth import get_user_model
from django.core.management.base import BaseCommand


class Command(BaseCommand):
    help = "Create the first admin account from YOSINT_ADMIN_* env vars if it does not exist."

    def handle(self, *args, **opts):
        username = os.environ.get("YOSINT_ADMIN_USER")
        password = os.environ.get("YOSINT_ADMIN_PASSWORD")
        if not username or not password:
            self.stdout.write("YOSINT_ADMIN_USER/PASSWORD not set; skipping admin creation.")
            return
        User = get_user_model()
        if User.objects.filter(username=username).exists():
            return
        User.objects.create_superuser(username, os.environ.get("YOSINT_ADMIN_EMAIL", ""), password)
        self.stdout.write(self.style.SUCCESS(f"Created admin user '{username}'."))
