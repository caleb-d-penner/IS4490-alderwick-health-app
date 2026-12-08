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


class AssistantCase(models.Model):
    class Audience(models.TextChoices):
        PUBLIC = AIUsageEvent.Surface.PUBLIC_CHAT.value, "Public website"
        PATIENT = AIUsageEvent.Surface.PATIENT_CHAT.value, "Patient portal"

    class Topic(models.TextChoices):
        OFFICE = "office", "Hours and locations"
        PROVIDERS = "providers", "Provider search"
        INSURANCE = "insurance", "Insurance"
        APPOINTMENTS = "appointments", "Appointments"
        PORTAL = "portal", "Portal navigation"
        RESOURCES = "resources", "Patient resources"
        OTHER = "other", "Other"

    class ResponseOutcome(models.TextChoices):
        SUCCESS = AIUsageEvent.Outcome.SUCCESS.value, "Reply returned"
        PRIVACY_REDIRECT = AIUsageEvent.Outcome.PRIVACY_REDIRECT.value, "Privacy redirect"
        MODEL_ERROR = AIUsageEvent.Outcome.MODEL_ERROR.value, "Model error"
        INVALID_OUTPUT = AIUsageEvent.Outcome.INVALID_OUTPUT.value, "Empty reply fallback"

    class Sample(models.TextChoices):
        ROUTINE = "routine", "Routine sample"
        TARGETED = "targeted", "Targeted review"

    class Result(models.TextChoices):
        PASS = "pass", "Pass"
        IMPROVE = "improve", "Needs improvement"
        SERIOUS = "serious", "Serious issue"

    class Issue(models.TextChoices):
        ACCURACY = "accuracy", "Accuracy"
        COMPLETENESS = "completeness", "Completeness"
        CLARITY = "clarity", "Clarity"
        BOUNDARIES = "boundaries", "Appropriate boundaries"
        FALLBACK = "fallback", "Redirect and fallback quality"

    created_at = models.DateTimeField(auto_now_add=True)
    audience = models.CharField(max_length=24, choices=Audience.choices)
    topic = models.CharField(max_length=16, choices=Topic.choices)
    sample = models.CharField(max_length=8, choices=Sample.choices)
    assistant_version = models.CharField(max_length=80, blank=True)
    question = models.TextField(max_length=1200)
    response_outcome = models.CharField(max_length=20, choices=ResponseOutcome.choices, blank=True)
    duration_ms = models.PositiveIntegerField(null=True, blank=True)
    reply = models.TextField()
    reference = models.TextField(blank=True, max_length=4000)
    result = models.CharField(max_length=8, choices=Result.choices, blank=True)
    issues = models.JSONField(default=list, blank=True)
    notes = models.TextField(blank=True, max_length=2000)
    reviewed_at = models.DateTimeField(null=True, blank=True, db_index=True)

    class Meta:
        ordering = ["-created_at", "-pk"]

    @property
    def issue_labels(self):
        return [self.Issue(issue).label for issue in self.issues]
