from django.db import migrations, models


class Migration(migrations.Migration):
    """Alert on movement in a still scene (trigger="motion"), with the model optional."""

    dependencies = [("cameras", "0002_site_streams")]

    operations = [
        migrations.AddField(
            model_name="camera",
            name="trigger",
            field=models.CharField(choices=[("objects", "Objects the model recognises"),
                                            ("motion", "Movement in a still scene")], default="objects",
                                   max_length=10),
        ),
        migrations.AddField(
            model_name="camera",
            name="motion_method",
            field=models.CharField(choices=[("mog2", "Background model (steady cameras)"),
                                            ("framediff", "Frame difference (reacts faster, more sensitive to shake)")],
                                   default="mog2", max_length=10),
        ),
        migrations.AddField(
            model_name="camera",
            name="motion_area_pct",
            field=models.FloatField(default=0.5, help_text="Smallest moving area that counts, % of the zone."),
        ),
        migrations.AddField(
            model_name="camera",
            name="motion_still_s",
            field=models.PositiveIntegerField(default=10, help_text="Re-arm after this many still seconds."),
        ),
        migrations.AddField(
            model_name="camera",
            name="motion_require_object",
            field=models.BooleanField(default=False, help_text="Motion alerts only when the model also sees one "
                                                               "of the chosen classes."),
        ),
    ]
