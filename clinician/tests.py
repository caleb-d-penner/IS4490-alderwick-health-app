import datetime
import json
from unittest.mock import patch

from django.db import connection
from django.test import TestCase
from django.test.utils import CaptureQueriesContext
from django.urls import reverse
from django.utils import timezone

from audit.models import AuditLog
from clinic.models import Allergy, Appointment, LabResult, Message, MessageThread, Problem, Visit
from clinic.testing import (
    local_dt,
    make_appointment,
    make_patient,
    make_provider,
    make_thread,
    make_user,
    make_visit,
    tomorrow,
)


class ClinicianTestCase(TestCase):
    @classmethod
    def setUpTestData(cls):
        cls.provider = make_provider(first_name="James", last_name="Whitaker")
        cls.colleague = make_provider()
        cls.patient = make_patient(provider=cls.provider)
        cls.stranger = make_patient(provider=cls.colleague)

    def setUp(self):
        self.client.force_login(self.provider.user)


class ClinicianAccessTests(ClinicianTestCase):
    def test_other_roles_denied(self):
        for role in ("patient", "front_office", "ai_engineer"):
            with self.subTest(role=role):
                self.client.force_login(make_user(role))
                self.assertEqual(self.client.get(reverse("clinician:dashboard")).status_code, 403)
                self.assertEqual(self.client.get(reverse("clinician:patients")).status_code, 403)
                self.assertEqual(self.client.get(reverse("clinician:message_summary_report")).status_code, 403)

    def test_doctor_without_provider_profile_gets_404(self):
        self.client.force_login(make_user("doctor"))
        self.assertEqual(self.client.get(reverse("clinician:dashboard")).status_code, 404)

    def test_pages_render(self):
        for name in ("dashboard", "schedule", "patients", "inbox", "message_summary_report"):
            with self.subTest(page=name):
                self.assertEqual(self.client.get(reverse(f"clinician:{name}")).status_code, 200)


class DashboardAndScheduleTests(ClinicianTestCase):
    def test_dashboard_lists_today_drafts_and_messages(self):
        today = local_dt(timezone.localdate(), 23, 0)
        appointment = make_appointment(patient=self.patient, provider=self.provider, start=today)
        draft = make_visit(patient=self.patient, provider=self.provider, status=Visit.Status.DRAFT)
        thread = make_thread(patient=self.patient, category="clinical")
        LabResult.objects.create(
            patient=self.patient, ordered_by=self.provider, test_name="LDL", value="180",
            flag=LabResult.Flag.HIGH, collected_on=timezone.localdate(),
        )
        context = self.client.get(reverse("clinician:dashboard")).context
        self.assertIn(appointment, context["todays"])
        self.assertIn(draft, context["drafts"])
        self.assertIn(thread, context["inbox"])
        self.assertEqual(context["awaiting_count"], 1)
        self.assertEqual(len(context["abnormal_labs"]), 1)

    def test_schedule_by_date(self):
        day = tomorrow()
        appointment = make_appointment(patient=self.patient, provider=self.provider, start=local_dt(day, 9))
        make_appointment(patient=self.stranger, provider=self.colleague, start=local_dt(day, 9))
        response = self.client.get(reverse("clinician:schedule") + f"?date={day.isoformat()}")
        self.assertEqual(list(response.context["appointments"]), [appointment])
        self.assertEqual(self.client.get(reverse("clinician:schedule") + "?date=bad").context["day"], timezone.localdate())


class ChartAccessTests(ClinicianTestCase):
    def test_patient_list_is_care_relationships_only(self):
        response = self.client.get(reverse("clinician:patients"))
        self.assertIn(self.patient, response.context["patients"])
        self.assertNotIn(self.stranger, response.context["patients"])
        search = self.client.get(reverse("clinician:patients") + f"?q={self.patient.last_name}")
        self.assertEqual(list(search.context["patients"]), [self.patient])

    def test_chart_is_audited(self):
        response = self.client.get(reverse("clinician:chart", args=[self.patient.pk]))
        self.assertEqual(response.status_code, 200)
        event = AuditLog.objects.get(action=AuditLog.Action.VIEW_CHART)
        self.assertEqual(event.patient, self.patient)
        self.assertEqual(event.user, self.provider.user)

    def test_chart_outside_care_relationship_is_denied_and_audited(self):
        response = self.client.get(reverse("clinician:chart", args=[self.stranger.pk]))
        self.assertEqual(response.status_code, 403)
        self.assertTrue(
            AuditLog.objects.filter(action=AuditLog.Action.ACCESS_DENIED, patient=self.stranger).exists()
        )
        self.assertFalse(AuditLog.objects.filter(action=AuditLog.Action.VIEW_CHART).exists())

    def test_scheduling_creates_care_relationship(self):
        make_appointment(patient=self.stranger, provider=self.provider, start=local_dt(tomorrow(), 9))
        self.assertEqual(self.client.get(reverse("clinician:chart", args=[self.stranger.pk])).status_code, 200)

    def test_visit_detail_respects_access(self):
        mine = make_visit(patient=self.patient, provider=self.colleague)
        theirs = make_visit(patient=self.stranger, provider=self.colleague)
        response = self.client.get(reverse("clinician:visit_detail", args=[mine.pk]))
        self.assertEqual(response.status_code, 200)
        self.assertFalse(response.context["can_edit"])
        self.assertEqual(self.client.get(reverse("clinician:visit_detail", args=[theirs.pk])).status_code, 403)


class PatientOverviewTests(ClinicianTestCase):
    def test_overview_uses_current_chart_data_and_keeps_chart_link(self):
        day = tomorrow()
        for hour, status in (
            (8, Appointment.Status.CANCELLED),
            (9, Appointment.Status.NO_SHOW),
            (10, Appointment.Status.SCHEDULED),
            (11, Appointment.Status.SCHEDULED),
        ):
            make_appointment(patient=self.patient, provider=self.colleague, start=local_dt(day, hour), status=status)
        visit_day = timezone.localdate() - datetime.timedelta(days=2)
        make_visit(patient=self.patient, provider=self.provider, visit_date=local_dt(visit_day, 9))
        make_visit(patient=self.patient, provider=self.provider, visit_date=local_dt(day, 9))
        Problem.objects.create(patient=self.patient, description="Active condition")
        Problem.objects.create(patient=self.patient, description="Resolved condition", status=Problem.Status.RESOLVED)
        Problem.objects.create(patient=self.stranger, description="Other patient's condition")
        for substance in ("A substance", "B substance", "C substance"):
            Allergy.objects.create(patient=self.patient, substance=substance)
        Allergy.objects.create(patient=self.patient, substance="Z substance", severity=Allergy.Severity.SEVERE)

        response = self.client.get(reverse("clinician:patients"))
        self.assertContains(response, "Patient at a Glance")
        self.assertContains(response, reverse("clinician:chart", args=[self.patient.pk]))
        self.assertContains(response, "Active condition")
        self.assertNotContains(response, "Resolved condition")
        self.assertNotContains(response, "Other patient")
        self.assertContains(response, f"{day:%b} {day.day}, {day.year} at 10:00 AM · Follow Up")
        self.assertContains(response, f"{visit_day:%b} {visit_day.day}, {visit_day.year}")
        self.assertContains(response, "Z substance (severe)")
        self.assertNotContains(response, "C substance")
        self.assertContains(response, "more in chart")
        event = AuditLog.objects.get(action=AuditLog.Action.VIEW_CHART)
        self.assertEqual(event.patient, self.patient)
        self.assertEqual(event.user, self.provider.user)
        self.assertEqual(event.details, {"section": "overview"})

    def test_only_authorized_threads_awaiting_reply_are_indicated(self):
        make_thread(patient=self.patient, category=MessageThread.Category.APPOINTMENTS)
        closed = make_thread(patient=self.patient, category=MessageThread.Category.CLINICAL)
        closed.status = MessageThread.Status.CLOSED
        closed.save(update_fields=["status"])
        colleague_thread = make_thread(patient=self.patient, category=MessageThread.Category.CLINICAL)
        colleague_thread.assigned_provider = self.colleague
        colleague_thread.save(update_fields=["assigned_provider"])
        replied = make_thread(patient=self.patient, category=MessageThread.Category.CLINICAL)
        Message.objects.create(
            thread=replied, sender=self.provider.user, sender_name="Clinician",
            from_patient=False, body="Synthetic reply",
        )
        url = reverse("clinician:patients")
        response = self.client.get(url)
        self.assertNotContains(response, "Patient messages awaiting reply")
        self.assertContains(response, "No upcoming appointment.")
        self.assertContains(response, "No visit recorded")
        self.assertContains(response, "None documented")

        make_thread(
            patient=self.patient, category=MessageThread.Category.PRESCRIPTION, body="Synthetic refill request",
        )
        response = self.client.get(url)
        self.assertContains(response, "Patient messages awaiting reply")
        self.assertNotContains(response, "Synthetic refill request")

    def test_overview_reads_are_batched_across_patients(self):
        url = reverse("clinician:patients")
        with CaptureQueriesContext(connection) as one_patient:
            self.assertEqual(self.client.get(url).status_code, 200)
        make_patient(provider=self.provider)
        with CaptureQueriesContext(connection) as two_patients:
            self.assertEqual(self.client.get(url).status_code, 200)
        self.assertEqual(
            sum(query["sql"].lstrip().startswith("SELECT") for query in one_patient),
            sum(query["sql"].lstrip().startswith("SELECT") for query in two_patients),
        )


class NoteTests(ClinicianTestCase):
    def note_data(self, **overrides):
        data = {
            "chief_complaint": "Follow-up",
            "blood_pressure": "128/82",
            "heart_rate": "72",
            "temperature_f": "98.4",
            "weight_lb": "180",
            "height_in": "70",
            "oxygen_saturation": "98",
            "subjective": "Doing well.",
            "objective": "Normal exam.",
            "assessment": "1. Hypertension, controlled.",
            "plan": "- Continue lisinopril.",
            "patient_instructions": "Keep taking your medicine.",
        }
        data.update(overrides)
        return data

    def test_start_note_creates_one_draft_per_appointment(self):
        appointment = make_appointment(patient=self.patient, provider=self.provider, start=local_dt(tomorrow(), 9))
        first = self.client.get(reverse("clinician:start_note", args=[appointment.pk]))
        visit = Visit.objects.get(appointment=appointment)
        self.assertRedirects(first, reverse("clinician:edit_note", args=[visit.pk]))
        self.client.get(reverse("clinician:start_note", args=[appointment.pk]))
        self.assertEqual(Visit.objects.filter(appointment=appointment).count(), 1)
        self.assertEqual(visit.status, Visit.Status.DRAFT)

    def test_cannot_start_note_for_colleagues_or_cancelled_appointments(self):
        theirs = make_appointment(patient=self.stranger, provider=self.colleague, start=local_dt(tomorrow(), 9))
        self.assertEqual(self.client.get(reverse("clinician:start_note", args=[theirs.pk])).status_code, 404)
        cancelled = make_appointment(
            patient=self.patient, provider=self.provider, start=local_dt(tomorrow(), 10), status=Appointment.Status.CANCELLED
        )
        self.assertRedirects(self.client.get(reverse("clinician:start_note", args=[cancelled.pk])), reverse("clinician:schedule"))

    def test_save_draft(self):
        visit = make_visit(patient=self.patient, provider=self.provider, status=Visit.Status.DRAFT, assessment="", plan="")
        response = self.client.post(reverse("clinician:edit_note", args=[visit.pk]), self.note_data(save="1"))
        self.assertRedirects(response, reverse("clinician:edit_note", args=[visit.pk]))
        visit.refresh_from_db()
        self.assertEqual(visit.blood_pressure, "128/82")
        self.assertEqual(visit.status, Visit.Status.DRAFT)
        self.assertTrue(AuditLog.objects.filter(action=AuditLog.Action.SAVE_VISIT_NOTE).exists())

    def test_signing_requires_assessment_and_plan(self):
        visit = make_visit(patient=self.patient, provider=self.provider, status=Visit.Status.DRAFT)
        response = self.client.post(reverse("clinician:edit_note", args=[visit.pk]), self.note_data(plan="", sign="1"))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "required before signing")
        visit.refresh_from_db()
        self.assertEqual(visit.status, Visit.Status.DRAFT)

    def test_sign_note_completes_appointment(self):
        appointment = make_appointment(
            patient=self.patient, provider=self.provider, start=local_dt(timezone.localdate(), 0, 20),
            status=Appointment.Status.CHECKED_IN,
        )
        visit = make_visit(patient=self.patient, provider=self.provider, status=Visit.Status.DRAFT, appointment=appointment)
        response = self.client.post(reverse("clinician:edit_note", args=[visit.pk]), self.note_data(sign="1"))
        self.assertRedirects(response, reverse("clinician:visit_detail", args=[visit.pk]))
        visit.refresh_from_db()
        appointment.refresh_from_db()
        self.assertTrue(visit.is_signed)
        self.assertEqual(visit.signed_by, self.provider.user)
        self.assertEqual(appointment.status, Appointment.Status.COMPLETED)
        self.assertTrue(AuditLog.objects.filter(action=AuditLog.Action.SIGN_VISIT_NOTE).exists())

    def test_signed_notes_are_locked(self):
        visit = make_visit(patient=self.patient, provider=self.provider)
        response = self.client.get(reverse("clinician:edit_note", args=[visit.pk]))
        self.assertRedirects(response, reverse("clinician:visit_detail", args=[visit.pk]))

    def test_cannot_edit_colleagues_note(self):
        visit = make_visit(patient=self.patient, provider=self.colleague, status=Visit.Status.DRAFT)
        self.assertEqual(self.client.get(reverse("clinician:edit_note", args=[visit.pk])).status_code, 403)

    def test_blood_pressure_format(self):
        visit = make_visit(patient=self.patient, provider=self.provider, status=Visit.Status.DRAFT)
        response = self.client.post(reverse("clinician:edit_note", args=[visit.pk]), self.note_data(blood_pressure="high"))
        self.assertEqual(response.status_code, 200)
        self.assertIn("blood_pressure", response.context["form"].errors)


class ClinicianMessagingTests(ClinicianTestCase):
    def test_inbox_shows_assigned_clinical_threads_only(self):
        mine = make_thread(patient=self.patient, category="clinical")
        billing = make_thread(patient=self.patient, category="billing")
        theirs = make_thread(patient=self.stranger, category="clinical")
        threads = list(self.client.get(reverse("clinician:inbox")).context["threads"])
        self.assertEqual(threads, [mine])
        self.assertEqual(self.client.get(reverse("clinician:thread", args=[theirs.pk])).status_code, 404)
        self.assertEqual(self.client.get(reverse("clinician:thread", args=[billing.pk])).status_code, 404)

    def test_summary_report_includes_only_my_clinical_threads(self):
        mine = make_thread(patient=self.patient, category="clinical")
        theirs = make_thread(patient=self.stranger, category="clinical")
        billing = make_thread(patient=self.patient, category="billing")
        response_data = {
            "threads": [
                {"thread_id": mine.pk, "urgency": "uncertain", "summary": "Clinical question."},
            ]
        }

        with patch("clinic.message_summaries.gemini.generate_text", return_value=json.dumps(response_data)):
            response = self.client.post(reverse("clinician:message_summary_report"))

        report_items = [item for group in response.context["report_groups"] for item in group["items"]]
        self.assertEqual([item["thread"].pk for item in report_items], [mine.pk])
        self.assertNotIn(theirs.pk, [item["thread"].pk for item in report_items])
        self.assertNotIn(billing.pk, [item["thread"].pk for item in report_items])

    def test_reply_and_close(self):
        thread = make_thread(patient=self.patient, category="test_results")
        self.client.post(reverse("clinician:thread", args=[thread.pk]), {"body": "Your results look good."})
        reply = thread.messages.last()
        self.assertEqual(reply.sender_name, self.provider.display_name)
        self.assertFalse(reply.from_patient)
        self.client.post(reverse("clinician:thread", args=[thread.pk]), {"action": "close"})
        thread.refresh_from_db()
        self.assertEqual(thread.status, MessageThread.Status.CLOSED)
        closed = self.client.get(reverse("clinician:inbox") + "?status=closed").context["threads"]
        self.assertIn(thread, closed)


class VisitBriefTests(ClinicianTestCase):
    def setUp(self):
        super().setUp()
        self.appointment = make_appointment(
            patient=self.patient, provider=self.provider, start=local_dt(tomorrow(), 9),
            reason="Blood pressure follow-up",
        )
        self.url = reverse("clinician:visit_brief", args=[self.appointment.pk])
        model = patch("clinician.visit_prep.gemini.generate_text")
        self.generate = model.start()
        self.addCleanup(model.stop)

    def test_schedule_links_to_brief_and_get_does_not_call_gemini(self):
        schedule = reverse("clinician:schedule") + f"?date={tomorrow().isoformat()}"
        self.assertContains(self.client.get(schedule), self.url)
        response = self.client.get(self.url)
        self.assertContains(response, "Generate visit brief")
        self.assertIn("no-store", response["Cache-Control"])
        self.generate.assert_not_called()

    def test_combines_authorized_sources_and_links_to_exact_records(self):
        note = make_visit(patient=self.patient, provider=self.provider, plan="Bring home cuff readings")
        make_visit(patient=self.patient, provider=self.provider, status=Visit.Status.DRAFT)
        make_visit(patient=self.stranger, provider=self.colleague)
        lab = LabResult.objects.create(
            patient=self.patient, test_name="Creatinine", value="1.0",
            unit="mg/dL", collected_on=timezone.localdate(),
        )
        thread = make_thread(patient=self.patient, category="clinical", body="I will bring my log.")
        make_thread(patient=self.patient, category="billing")
        reassigned = make_thread(patient=self.patient, category="clinical")
        reassigned.assigned_provider = self.colleague
        reassigned.save(update_fields=["assigned_provider"])
        ids = [f"note-{note.pk}", f"lab-{lab.pk}", f"thread-{thread.pk}"]
        self.generate.return_value = json.dumps({
            "items": [{"text": "Review the home readings alongside the recent result.", "source_ids": ids}],
        })

        with self.assertLogs("alderwick.ai.visit_prep", level="INFO") as logs:
            response = self.client.post(self.url)

        payload = json.loads(self.generate.call_args.args[0])
        self.assertEqual(payload["appointment_reason"], self.appointment.reason)
        self.assertEqual([record["id"] for record in payload["records"]], ids)
        self.assertContains(response, reverse("clinician:visit_detail", args=[note.pk]))
        chart_url = reverse("clinician:chart", args=[self.patient.pk])
        self.assertContains(response, f"{chart_url}#lab-{lab.pk}")
        self.assertContains(self.client.get(chart_url), f'id="lab-{lab.pk}"')
        self.assertContains(response, reverse("clinician:thread", args=[thread.pk]))
        self.assertIn("outcome=success", logs.output[0])
        self.assertIn(f'request_id={response["X-Request-ID"]}', logs.output[0])
        self.assertNotIn("Bring home cuff readings", logs.output[0])

    def test_other_roles_or_providers_cannot_generate_brief(self):
        self.client.force_login(self.colleague.user)
        self.assertEqual(self.client.post(self.url).status_code, 404)
        self.client.force_login(self.patient.user)
        self.assertEqual(self.client.post(self.url).status_code, 403)
        self.generate.assert_not_called()

    def test_cancelled_appointment_is_unavailable(self):
        self.appointment.status = Appointment.Status.CANCELLED
        self.appointment.save(update_fields=["status"])
        self.assertEqual(self.client.post(self.url).status_code, 404)
        self.generate.assert_not_called()

    def test_no_eligible_records_skips_gemini(self):
        self.assertContains(self.client.post(self.url), "No eligible signed notes")
        self.generate.assert_not_called()

    def test_invalid_citations_hide_generated_text(self):
        make_visit(patient=self.patient, provider=self.provider)
        self.generate.return_value = json.dumps({
            "items": [{"text": "Unverified claim", "source_ids": ["note-unknown"]}],
        })
        response = self.client.post(self.url)
        self.assertContains(response, "could not be validated")
        self.assertNotContains(response, "Unverified claim")

    def test_gemini_error_keeps_chart_available(self):
        from clinic.gemini import GeminiError

        make_visit(patient=self.patient, provider=self.provider)
        self.generate.side_effect = GeminiError("simulated timeout")
        response = self.client.post(self.url)
        self.assertContains(response, "Gemini is unavailable")
        self.assertContains(response, reverse("clinician:chart", args=[self.patient.pk]))
        self.assertNotContains(response, "simulated timeout")
