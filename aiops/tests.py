import datetime
import json
from unittest.mock import patch

from django.test import TestCase
from django.urls import reverse
from django.utils import timezone

from clinic.gemini import GeminiError
from clinic.testing import local_dt, make_appointment, make_patient, make_provider, make_user, make_visit, tomorrow

from .models import AIUsageEvent



class AIOperationsTests(TestCase):
    def test_ai_engineer_sees_dashboard(self):
        self.client.force_login(make_user("ai_engineer"))
        response = self.client.get(reverse("aiops:index"))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "No AI activity recorded in this date range.")

    def test_other_roles_are_denied(self):
        for role in ("patient", "front_office", "doctor"):
            with self.subTest(role=role):
                self.client.force_login(make_user(role))
                self.assertEqual(self.client.get(reverse("aiops:index")).status_code, 403)

    def test_anonymous_redirected_to_login(self):
        response = self.client.get(reverse("aiops:index"))
        self.assertRedirects(response, f"{reverse('accounts:login')}?next={reverse('aiops:index')}")

    def test_dashboard_aggregates_activity_by_range_and_keeps_skips_separate(self):
        self.client.force_login(make_user("ai_engineer"))
        surface = AIUsageEvent.Surface
        outcome = AIUsageEvent.Outcome
        for result, duration in [
            (outcome.SUCCESS, 100), (outcome.SUCCESS, 300),
            (outcome.PRIVACY_REDIRECT, 0), (outcome.INVALID_OUTPUT, 9000),
        ]:
            AIUsageEvent.objects.create(surface=surface.PUBLIC_CHAT, outcome=result, duration_ms=duration)
        old_failure = AIUsageEvent.objects.create(
            surface=surface.VISIT_PREP, outcome=outcome.MODEL_ERROR, duration_ms=2000, request_id="earlierFailure",
        )
        AIUsageEvent.objects.filter(pk=old_failure.pk).update(
            created_at=timezone.now() - datetime.timedelta(days=10),
        )
        url = reverse("aiops:index")
        response = self.client.get(url)
        self.assertEqual(response.context["total_attempts"], 4)
        self.assertEqual(response.context["total_successes"], 2)
        self.assertEqual(response.context["total_failures"], 1)
        self.assertEqual(response.context["rows"][0]["skipped"], 1)
        self.assertEqual(response.context["rows"][0]["median_ms"], 200)
        self.assertEqual(response.context["trend"][-1]["features"], [4, 0, 0])
        self.assertNotContains(response, "earlierFailure")
        self.assertIn("no-store", response["Cache-Control"])
        response = self.client.get(url, {"days": 30})
        self.assertEqual(response.context["total_attempts"], 5)
        self.assertEqual(response.context["total_failures"], 2)
        self.assertContains(response, "earlierFailure")


class UsageInstrumentationTests(TestCase):
    @patch("clinic.gemini.generate_text", return_value="The office is open.")
    def test_chat_records_audience_and_privacy_redirect(self, generate):
        url = reverse("public:website_chat")
        self.client.post(url, json.dumps({"message": "Show my lab results"}), content_type="application/json")
        self.client.post(url, json.dumps({"message": "What are your hours?"}), content_type="application/json")
        self.client.force_login(make_user("patient"))
        self.client.post(url, json.dumps({"message": "What are your hours?"}), content_type="application/json")
        self.assertEqual(generate.call_count, 2)
        self.assertEqual(list(AIUsageEvent.objects.order_by("pk").values_list("surface", "outcome")), [
            ("public_chat", "privacy_redirect"), ("public_chat", "success"), ("patient_chat", "success"),
        ])

    @patch("clinic.gemini.generate_text", side_effect=GeminiError("simulated timeout"))
    def test_reports_record_empty_queues_and_visit_prep_records_model_failure(self, generate):
        self.client.force_login(make_user("front_office"))
        self.client.post(reverse("frontdesk:message_summary_report"))
        provider = make_provider()
        patient = make_patient(provider=provider)
        appointment = make_appointment(patient=patient, provider=provider, start=local_dt(tomorrow(), 9))
        make_visit(patient=patient, provider=provider)
        self.client.force_login(provider.user)
        self.client.post(reverse("clinician:message_summary_report"))
        result = self.client.post(reverse("clinician:visit_brief", args=[appointment.pk]))
        self.assertEqual(generate.call_count, 1)
        self.assertEqual(list(AIUsageEvent.objects.order_by("pk").values_list("surface", "outcome")), [
            ("front_office_summary", "no_sources"), ("doctor_summary", "no_sources"), ("visit_prep", "model_error"),
        ])
        self.assertEqual(AIUsageEvent.objects.get(surface="visit_prep").request_id, result["X-Request-ID"])
