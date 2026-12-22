from django.db import migrations, models


class Migration(migrations.Migration):
    """USB webcams (kind="usb", url = /dev/videoN)."""

    dependencies = [("cameras", "0003_motion_trigger")]

    operations = [
        migrations.AlterField(
            model_name="camera",
            name="kind",
            field=models.CharField(choices=[("url", "Stream URL (RTSP / HTTP)"),
                                            ("site", "YouTube / Twitch live stream"),
                                            ("usb", "USB webcam on this server")], default="url", max_length=20),
        ),
        migrations.AlterField(
            model_name="camera",
            name="url",
            field=models.CharField(help_text="Stream URL without credentials, the YouTube/Twitch page, or a webcam "
                                             "device (/dev/videoN).", max_length=1000),
        ),
    ]
