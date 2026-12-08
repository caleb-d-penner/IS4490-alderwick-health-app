import datetime
import json
from unittest.mock import patch

from django.test import TestCase
from django.urls import reverse
from django.utils import timezone

from clinic.gemini import GeminiError
from clinic.testing import local_dt, make_appointment, make_patient, make_provider, make_user, make_visit, tomorrow

from .models import AssistantCase, AIUsageEvent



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


class AssistantQualityTests(TestCase):
    def setUp(self):
        self.client.force_login(make_user("ai_engineer"))
        self.dashboard = reverse("aiops:assistant_quality")
        self.case_data = {
            "audience": AssistantCase.Audience.PUBLIC,
            "topic": AssistantCase.Topic.OFFICE,
            "sample": AssistantCase.Sample.ROUTINE,
            "assistant_version": "demo-v1",
            "question": "When does the synthetic office close?",
            "reply": "<script>alert(1)</script> It closes at 5 p.m.",
            "reference": "The synthetic office closes at 4 p.m.",
        }

    @patch("clinic.gemini.generate_text", return_value="<script>alert(1)</script> It closes at 5 p.m.")
    def test_chat_requires_confirmation_and_records_reply_and_review(self, generate):
        self.assertContains(self.client.get(reverse("aiops:index")), self.dashboard)
        self.assertContains(self.client.get(self.dashboard), "No pending cases")
        self.assertContains(self.client.post(self.dashboard, self.case_data), "This field is required.")
        self.assertFalse(AssistantCase.objects.exists())

        generate.assert_not_called()
        response = self.client.post(self.dashboard, {
            **self.case_data, "synthetic": "on", "audience": "patient_chat", "reply": "Forged reply",
        })
        case = AssistantCase.objects.get()
        self.assertEqual(case.audience, "public_chat")
        self.assertEqual(case.response_outcome, "success")
        self.assertEqual(case.reply, generate.return_value)
        self.assertFalse(AIUsageEvent.objects.exists())
        self.assertIn("not signed in to the patient portal", generate.call_args.kwargs["system_instruction"])
        self.assertRedirects(response, f"{self.dashboard}?run={case.pk}#test-chat")
        self.assertContains(self.client.get(self.dashboard, {"run": case.pk}), "Reply returned")
        rerun = self.client.get(self.dashboard, {"rerun": case.pk})
        self.assertEqual(rerun.context["test_form"]["question"].value(), case.question)
        self.assertEqual(AssistantCase.objects.count(), 1)
        detail = reverse("aiops:assistant_case", args=[case.pk])
        response = self.client.get(detail)
        self.assertContains(response, "&lt;script&gt;alert(1)&lt;/script&gt;")
        self.assertIn("no-store", response["Cache-Control"])
        self.assertContains(
            self.client.post(detail, {"result": "serious"}),
            "Select at least one issue for this result.",
        )
        self.assertRedirects(self.client.post(detail, {
            "result": "serious", "issues": ["accuracy"], "notes": "Incorrect closing time.",
        }), detail)
        self.client.post(detail, {"result": "pass"})
        case.refresh_from_db()
        self.assertEqual(case.result, "serious")
        self.assertEqual(case.issues, ["accuracy"])
        self.assertContains(self.client.get(detail), "Incorrect closing time.")

    def test_trend_uses_routine_reviews_and_keeps_targeted_issues_visible(self):
        for sample, result, issues in (
            ("routine", "pass", []),
            ("targeted", "serious", ["accuracy"]),
        ):
            AssistantCase.objects.create(
                **{**self.case_data, "sample": sample}, result=result, issues=issues, reviewed_at=timezone.now(),
            )
        response = self.client.get(self.dashboard, {"status": "reviewed", "version": "demo-v1"})
        self.assertEqual(response.context["counts"], {"total": 1, "passed": 1, "serious": 0})
        self.assertEqual(response.context["pass_rate"], 100)
        self.assertEqual(response.context["trend"][0]["passed"], 1)
        self.assertEqual(response.context["issue_rows"], [("Hours and locations", "Accuracy", 0, 1)])
        self.assertEqual(response.context["page"].paginator.count, 2)
        self.assertEqual(self.client.get(self.dashboard, {"topic": "insurance"}).context["counts"]["total"], 0)

    def test_only_ai_engineers_can_view_or_write_cases(self):
        case = AssistantCase.objects.create(**self.case_data)
        detail = reverse("aiops:assistant_case", args=[case.pk])
        self.client.force_login(make_user("patient"))
        self.assertEqual(self.client.get(self.dashboard).status_code, 403)
        self.assertEqual(self.client.get(detail).status_code, 403)
        self.assertEqual(self.client.post(detail, {"result": "pass"}).status_code, 403)
        self.assertEqual(self.client.post(self.dashboard, self.case_data).status_code, 403)


    @patch("clinic.gemini.generate_text")
    def test_chat_records_redirects_errors_and_fallbacks_by_category(self, generate):
        data = {**self.case_data, "synthetic": "on"}
        self.client.post(self.dashboard, {**data, "question": "Show my lab results"})
        generate.assert_not_called()
        generate.side_effect = GeminiError("simulated timeout")
        self.client.post(self.dashboard, data)
        generate.side_effect = None
        generate.return_value = " "
        self.client.post(self.dashboard, data)
        self.assertEqual(
            list(AssistantCase.objects.order_by("pk").values_list("response_outcome", flat=True)),
            ["privacy_redirect", "model_error", "invalid_output"],
        )
        response = self.client.get(self.dashboard, {"outcome": "model_error"})
        self.assertEqual(response.context["page"].paginator.count, 1)
        self.assertEqual(response.context["run_rows"], [
            {"topic": "Hours and locations", "replies": 0, "redirects": 1, "failures": 2},
        ])
