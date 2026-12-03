from django import forms

from .models import SiteSettings


class SiteSettingsForm(forms.ModelForm):
    class Meta:
        model = SiteSettings
        exclude = ["job_defaults"]  # wired up with the per-workflow schemas in milestone 2+
