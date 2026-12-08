from django import forms

from public.assistant import CHAT_MESSAGE_LIMIT

from .models import AssistantCase


class AssistantTestForm(forms.ModelForm):
    question = forms.CharField(
        max_length=CHAT_MESSAGE_LIMIT,
        widget=forms.Textarea(attrs={"rows": 2, "class": "input"}),
    )
    synthetic = forms.BooleanField(label="I confirm this question uses synthetic data only")

    class Meta:
        model = AssistantCase
        fields = ("topic", "sample", "assistant_version", "question", "reference", "synthetic")
        labels = {"reference": "Reference material"}
        widgets = {
            "topic": forms.Select(attrs={"class": "input"}),
            "sample": forms.Select(attrs={"class": "input"}),
            "assistant_version": forms.TextInput(attrs={"class": "input"}),
            "reference": forms.Textarea(attrs={"rows": 2, "class": "input"}),
        }


class AssistantReviewForm(forms.Form):
    result = forms.ChoiceField(
        choices=[("", "Select a result"), *AssistantCase.Result.choices],
        widget=forms.Select(attrs={"class": "input"}),
    )
    issues = forms.MultipleChoiceField(
        choices=AssistantCase.Issue.choices, widget=forms.CheckboxSelectMultiple, required=False,
    )
    notes = forms.CharField(
        required=False, max_length=2000, widget=forms.Textarea(attrs={"rows": 3, "class": "input"}),
    )

    def clean(self):
        cleaned = super().clean()
        result = cleaned.get("result")
        issues = cleaned.get("issues")
        if result and result != AssistantCase.Result.PASS and issues == []:
            self.add_error("issues", "Select at least one issue for this result.")
        elif result == AssistantCase.Result.PASS and issues:
            self.add_error("issues", "Clear the issue selections to record a pass.")
        return cleaned
