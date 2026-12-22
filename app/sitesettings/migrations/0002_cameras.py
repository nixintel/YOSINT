import django.core.validators
from django.db import migrations, models


class Migration(migrations.Migration):

    dependencies = [
        ("sitesettings", "0001_initial"),
    ]

    operations = [
        migrations.AddField(
            model_name="sitesettings",
            name="allow_cameras",
            field=models.BooleanField(default=False, help_text="Let project editors connect live camera feeds. The server then opens connections to the URLs they enter, so only enable this if you trust your users."),
        ),
        migrations.AddField(
            model_name="sitesettings",
            name="max_cameras",
            field=models.PositiveIntegerField(default=2, help_text="Cameras that can run at once on this server. Each one runs YOLO continuously: 1-2 for a CPU-only VM, more with a GPU.", validators=[django.core.validators.MinValueValidator(1), django.core.validators.MaxValueValidator(64)]),
        ),
        migrations.AddField(
            model_name="sitesettings",
            name="camera_retention_days",
            field=models.PositiveIntegerField(default=30, help_text="Alerts (and their snapshots and clips) older than this are deleted. 0 = keep forever.", validators=[django.core.validators.MaxValueValidator(3650)]),
        ),
    ]
