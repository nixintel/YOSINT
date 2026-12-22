from django.db import migrations, models


class Migration(migrations.Migration):
    """YouTube / Twitch cameras (kind="site") and the "offline" state for channels that aren't live."""

    dependencies = [("cameras", "0001_initial")]

    operations = [
        migrations.AlterField(
            model_name="camera",
            name="kind",
            field=models.CharField(choices=[("url", "Stream URL (RTSP / HTTP)"),
                                            ("site", "YouTube / Twitch live stream")], default="url", max_length=20),
        ),
        migrations.AlterField(
            model_name="camera",
            name="state",
            field=models.CharField(choices=[("stopped", "Stopped"), ("connecting", "Connecting"), ("live", "Live"),
                                            ("offline", "Channel offline"), ("error", "Error")],
                                   default="stopped", max_length=12),
        ),
        migrations.AlterField(
            model_name="camera",
            name="url",
            field=models.CharField(help_text="Stream URL without credentials, or the YouTube/Twitch page.",
                                   max_length=1000),
        ),
    ]
