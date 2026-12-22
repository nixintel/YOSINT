from django.db import migrations, models


class Migration(migrations.Migration):
    dependencies = [("sitesettings", "0002_cameras")]

    operations = [
        migrations.AddField(
            model_name="sitesettings",
            name="allow_usb_cameras",
            field=models.BooleanField(
                default=False,
                help_text="Let staff connect webcams plugged into this server (Linux: run ./setup.sh --usb first). On "
                "Windows/macOS, use tools/webcam-relay instead: that webcam is an ordinary RTSP camera."),
        ),
    ]
