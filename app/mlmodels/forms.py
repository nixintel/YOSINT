from django import forms

from .models import MLModel


class ModelUploadForm(forms.Form):
    file = forms.FileField(label=".pt weights file", widget=forms.ClearableFileInput(attrs={"accept": ".pt"}))
    name = forms.CharField(max_length=200, required=False, help_text="Defaults to the file name.")
    description = forms.CharField(widget=forms.Textarea(attrs={"rows": 2}), required=False)
    scope = forms.ChoiceField(choices=MLModel.SCOPES, initial=MLModel.GLOBAL, required=False,
                              help_text="Staff only. Other users' uploads are always private to them.")
