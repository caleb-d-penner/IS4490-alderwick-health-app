from django.db import models


class AIUsageEvent(models.Model):
    class Surface(models.TextChoices):
        PUBLIC_CHAT = "public_chat", "Public chat"
        PATIENT_CHAT = "patient_chat", "Signed-in patient chat"
        FRONT_OFFICE_SUMMARY = "front_office_summary", "Front Office summaries"
        DOCTOR_SUMMARY = "doctor_summary", "Doctor summaries"
        VISIT_PREP = "visit_prep", "Visit prep"

    class Outcome(models.TextChoices):
        SUCCESS = "success", "Success"
        MODEL_ERROR = "model_error", "Gemini error"
        INVALID_OUTPUT = "invalid_output", "Invalid model output"
        NO_SOURCES = "no_sources", "No eligible records"
        PRIVACY_REDIRECT = "privacy_redirect", "Directed to patient portal"

    created_at = models.DateTimeField(auto_now_add=True, db_index=True)
    surface = models.CharField(max_length=24, choices=Surface.choices)
    outcome = models.CharField(max_length=20, choices=Outcome.choices)
    duration_ms = models.PositiveIntegerField()
    request_id = models.CharField(max_length=32, blank=True)

    class Meta:
        ordering = ["-created_at", "-pk"]
