import datetime
from unittest import mock

from django.contrib.auth.models import AnonymousUser
from django.test import RequestFactory, TestCase
from django.urls import reverse
from django.utils import timezone

from audit.models import AuditLog
from clinic.models import (
    Allergy,
    Appointment,
    AppointmentRequest,
    LabResult,
    Medication,
    Message,
    MessageThread,
    OfficeHours,
    PolicyDocument,
    Problem,
    Visit,
)
from clinic.testing import make_appointment_type, make_office, make_patient, make_plan, make_provider, make_specialty, make_user
from public.chat_tools import (
    give_office_info,
    make_get_appointments_tool,
    make_get_health_info_tool,
    make_summarize_messages_tool,
    make_summarize_test_results_tool,
    make_summarize_visit_notes_tool,
    read_doctors,
    read_insurance,
    read_patient_resources,
    request_appointment,
)


def request_data(**overrides):
    data = {
        "first_name": "Rae",
        "last_name": "Visitor",
        "date_of_birth": "1991-02-03",
        "email": "rae@example.com",
        "phone": "",
        "is_new_patient": "on",
        "insurance_plan": "",
        "insurance_other": "Out-of-state plan",
        "preferred_specialty": "",
        "preferred_provider": "",
        "preferred_office": "",
        "preferred_times": "Mornings",
        "reason": "Annual checkup",
        "acknowledge": "on",
    }
    data.update(overrides)
    return data


class DirectoryPageTests(TestCase):
    @classmethod
    def setUpTestData(cls):
        cls.plan = make_plan(name="SilverPeak PPO", code="silverpeak-ppo")
        cls.peds = make_specialty(name="Pediatrics", slug="pediatrics")
        cls.derm = make_specialty(name="Dermatology", slug="dermatology")
        cls.sandy = make_office(
            name="Alderwick Sandy Clinic",
            slug="sandy",
            description="Family and specialty care in Sandy.",
            services="Primary care\nDermatology",
            parking_notes="Free parking is available.",
            accessibility_notes="Accessible entrance.",
            fax="(801) 555-0199",
        )
        OfficeHours.objects.create(office=cls.sandy, weekday=0, opens=datetime.time(8), closes=datetime.time(17))
        cls.virtual = make_office(name="Alderwick Virtual Care", slug="virtual-care", is_virtual=True)
        cls.liu = make_provider(
            first_name="Grace", last_name="Liu", slug="grace-liu", specialty=cls.peds, office=cls.sandy,
            languages="English, Mandarin", plans=[cls.plan], accepting_new_patients=True, offers_telehealth=False,
        )
        cls.brooks = make_provider(
            first_name="Natalie", last_name="Brooks", slug="natalie-brooks", specialty=cls.derm, office=cls.sandy,
            languages="English", accepting_new_patients=False, offers_telehealth=True, gender="M",
        )
        cls.hidden = make_provider(first_name="Gone", last_name="Away", slug="gone-away", is_active=False)
        PolicyDocument.objects.create(
            title="New Patient Policy", slug="new-patients", category="patient_policy", summary="s",
            body="## Bring\n- Insurance card", effective_date=datetime.date(2026, 1, 1),
        )
        PolicyDocument.objects.create(
            title="Internal memo", slug="internal", category="privacy", summary="s", body="secret",
            effective_date=datetime.date(2026, 1, 1), is_public=False,
        )

    def names(self, response):
        return [p.last_name for p, _ in response.context["results"]]

    def test_home(self):
        response = self.client.get(reverse("public:home"))
        self.assertContains(response, "Pediatrics")
        self.assertContains(response, "Alderwick Sandy Clinic")
        self.assertEqual(response.context["provider_count"], 2)

    def test_website_assistant_starts_closed(self):
        response = self.client.get(reverse("public:home"))
        self.assertContains(response, '<aside class="chatbot is-collapsed"', html=False)
        self.assertContains(response, 'aria-expanded="false"', html=False)
        self.assertContains(response, '<section class="chatbot-panel" id="chatbot-panel" aria-labelledby="assistant-heading" hidden>', html=False)
        self.assertContains(response, "Alderwick front office")

    @mock.patch("clinic.gemini.generate_text")
    def test_unauthenticated_chat_never_sends_private_record_request_to_ai(self, generate_text):
        response = self.client.post(
            reverse("public:website_chat"),
            data='{"message": "What are Jordan Lee’s lab results?"}',
            content_type="application/json",
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json()["reply"],
            "For privacy, I can’t access, confirm, or discuss anyone’s private medical or account information here. "
            "Please sign in to the patient portal to view your own information, or call the office for help.",
        )
        generate_text.assert_not_called()

    @mock.patch("clinic.gemini.generate_text")
    def test_staff_session_is_not_treated_as_a_patient_portal_session(self, generate_text):
        self.client.force_login(make_user("front_office"))
        response = self.client.post(
            reverse("public:website_chat"),
            data='{"message": "Show me this patient’s medication list."}',
            content_type="application/json",
        )
        self.assertEqual(
            response.json()["reply"],
            "For privacy, I can’t access, confirm, or discuss anyone’s private medical or account information here. "
            "Please sign in to the patient portal to view your own information, or call the office for help.",
        )
        generate_text.assert_not_called()

    @mock.patch("clinic.gemini.generate_text", return_value="We are open weekdays.")
    def test_public_chat_uses_front_office_privacy_rules(self, generate_text):
        response = self.client.post(
            reverse("public:website_chat"),
            data='{"message": "What are your office hours?"}',
            content_type="application/json",
        )
        self.assertEqual(response.json(), {"reply": "We are open weekdays."})
        instruction = generate_text.call_args.kwargs["system_instruction"]
        self.assertIn("front-office assistant", instruction)
        self.assertIn("not signed in to the patient portal", instruction)
        self.assertEqual(
            generate_text.call_args.kwargs["tools"],
            [read_doctors, give_office_info, read_insurance, read_patient_resources, request_appointment],
        )

    @mock.patch("clinic.gemini.generate_text", return_value="Use the Appointments page in your portal.")
    def test_patient_chat_gets_patient_portal_navigation_scope(self, generate_text):
        patient = make_patient()
        self.client.force_login(patient.user)
        response = self.client.post(
            reverse("public:website_chat"),
            data='{"message": "Where can I find my appointments?"}',
            content_type="application/json",
        )
        self.assertEqual(response.status_code, 200)
        self.assertIn("signed in to their patient portal", generate_text.call_args.kwargs["system_instruction"])
        private_tool_names = [tool.__name__ for tool in generate_text.call_args.kwargs["tools"][-5:]]
        self.assertEqual(
            private_tool_names,
            [
                "get_appointments",
                "get_health_info",
                "summarize_messages",
                "summarize_test_results",
                "summarize_visit_notes",
            ],
        )

    def test_get_appointments_returns_only_the_portal_patient_future_scheduled_appointments(self):
        patient = make_patient()
        other_patient = make_patient()
        appointment_type = make_appointment_type()
        now = timezone.now()
        future = Appointment.objects.create(
            patient=patient,
            provider=self.liu,
            office=self.sandy,
            appointment_type=appointment_type,
            start=now + datetime.timedelta(days=2),
            end=now + datetime.timedelta(days=2, minutes=30),
            reason="Annual checkup",
        )
        Appointment.objects.create(
            patient=patient,
            provider=self.liu,
            office=self.sandy,
            appointment_type=appointment_type,
            start=now - datetime.timedelta(days=2),
            end=now - datetime.timedelta(days=2) + datetime.timedelta(minutes=30),
        )
        Appointment.objects.create(
            patient=patient,
            provider=self.liu,
            office=self.sandy,
            appointment_type=appointment_type,
            start=now + datetime.timedelta(days=3),
            end=now + datetime.timedelta(days=3, minutes=30),
            status=Appointment.Status.CANCELLED,
        )
        Appointment.objects.create(
            patient=other_patient,
            provider=self.liu,
            office=self.sandy,
            appointment_type=appointment_type,
            start=now + datetime.timedelta(days=4),
            end=now + datetime.timedelta(days=4, minutes=30),
        )
        request = RequestFactory().get("/chat/")
        request.user = patient.user

        result = make_get_appointments_tool(request)()

        self.assertEqual(len(result["appointments"]), 1)
        self.assertEqual(result["appointments"][0]["reason"], future.reason)
        self.assertEqual(result["appointments"][0]["provider"], self.liu.display_name)

    def test_get_appointments_rechecks_authentication_before_disclosing_information(self):
        request = RequestFactory().get("/chat/")
        request.user = AnonymousUser()
        self.assertEqual(
            make_get_appointments_tool(request)(),
            {"error": "Please sign in to the patient portal to view upcoming appointments."},
        )

    def test_get_health_info_returns_only_the_portal_patients_requested_summary_section(self):
        patient = make_patient()
        other_patient = make_patient()
        Allergy.objects.create(patient=patient, substance="Penicillin", reaction="Rash", severity=Allergy.Severity.MILD)
        Problem.objects.create(patient=patient, description="Asthma", status=Problem.Status.ACTIVE)
        Medication.objects.create(patient=patient, name="Albuterol", dose="2 puffs", frequency="As needed")
        Medication.objects.create(patient=patient, name="Old medication", is_active=False)
        Allergy.objects.create(patient=other_patient, substance="Latex", reaction="Hives")
        request = RequestFactory().get("/chat/")
        request.user = patient.user

        medications = make_get_health_info_tool(request)(topic="medications")
        full_summary = make_get_health_info_tool(request)()

        self.assertEqual([item["name"] for item in medications["current_medications"]], ["Albuterol"])
        self.assertNotIn("allergies", medications)
        self.assertEqual([item["substance"] for item in full_summary["allergies"]], ["Penicillin"])
        self.assertEqual([item["description"] for item in full_summary["health_conditions"]], ["Asthma"])

    def test_get_health_info_rechecks_authentication_before_disclosing_information(self):
        request = RequestFactory().get("/chat/")
        request.user = AnonymousUser()
        self.assertEqual(
            make_get_health_info_tool(request)(),
            {"error": "Please sign in to the patient portal to view health information."},
        )

    def test_summarize_messages_returns_only_the_portal_patients_threads(self):
        patient = make_patient()
        other_patient = make_patient()
        billing_thread = MessageThread.objects.create(
            patient=patient,
            subject="Billing question",
            category=MessageThread.Category.BILLING,
            queue=MessageThread.Queue.FRONT_OFFICE,
        )
        Message.objects.create(
            thread=billing_thread,
            sender=patient.user,
            sender_name=patient.full_name,
            from_patient=True,
            body="Can you explain my statement?",
        )
        Message.objects.create(
            thread=billing_thread,
            sender_name="Alderwick Front Office",
            body="We will review it and reply within two business days.",
        )
        other_thread = MessageThread.objects.create(
            patient=other_patient,
            subject="Other patient's message",
            category=MessageThread.Category.RECORDS,
            queue=MessageThread.Queue.FRONT_OFFICE,
        )
        Message.objects.create(thread=other_thread, sender_name="Other patient", from_patient=True, body="Private")
        request = RequestFactory().get("/chat/")
        request.user = patient.user
        tool = make_summarize_messages_tool(request)

        all_threads = tool()
        one_thread = tool(subject="Billing")
        other_thread_result = tool(thread_id=other_thread.pk)

        self.assertEqual([thread["subject"] for thread in all_threads["threads"]], ["Billing question"])
        self.assertEqual(one_thread["threads"][0]["messages"][1]["body"], "We will review it and reply within two business days.")
        self.assertEqual(other_thread_result, {"threads": []})

    def test_summarize_messages_rechecks_authentication_before_disclosing_information(self):
        request = RequestFactory().get("/chat/")
        request.user = AnonymousUser()
        self.assertEqual(
            make_summarize_messages_tool(request)(),
            {"error": "Please sign in to the patient portal to view message summaries."},
        )

    def test_summarize_test_results_defaults_to_the_patients_most_recent_panel(self):
        patient = make_patient()
        other_patient = make_patient()
        recent_date = timezone.localdate()
        old_date = recent_date - datetime.timedelta(days=30)
        latest_a = LabResult.objects.create(
            patient=patient,
            ordered_by=self.liu,
            panel="Complete Blood Count",
            test_name="Hemoglobin",
            value="14.1",
            unit="g/dL",
            reference_range="12.0-16.0",
            collected_on=recent_date,
        )
        LabResult.objects.create(
            patient=patient,
            ordered_by=self.liu,
            panel="Complete Blood Count",
            test_name="White blood cells",
            value="6.2",
            unit="K/uL",
            reference_range="4.0-11.0",
            collected_on=recent_date,
        )
        LabResult.objects.create(
            patient=patient,
            panel="Older panel",
            test_name="Older test",
            value="1",
            collected_on=old_date,
        )
        other_result = LabResult.objects.create(
            patient=other_patient,
            panel="Other patient's panel",
            test_name="Private test",
            value="Private",
            collected_on=recent_date + datetime.timedelta(days=1),
        )
        request = RequestFactory().get("/chat/")
        request.user = patient.user
        tool = make_summarize_test_results_tool(request)

        most_recent = tool()
        specific = tool(result_id=latest_a.pk)
        other_patient_result = tool(result_id=other_result.pk)

        self.assertEqual([result["test_name"] for result in most_recent["results"]], ["Hemoglobin", "White blood cells"])
        self.assertEqual([result["test_name"] for result in specific["results"]], ["Hemoglobin"])
        self.assertEqual(other_patient_result, {"results": []})

    def test_summarize_test_results_rechecks_authentication_before_disclosing_information(self):
        request = RequestFactory().get("/chat/")
        request.user = AnonymousUser()
        self.assertEqual(
            make_summarize_test_results_tool(request)(),
            {"error": "Please sign in to the patient portal to view test-result summaries."},
        )

    def test_summarize_visit_notes_defaults_to_the_patients_most_recent_signed_note(self):
        patient = make_patient()
        other_patient = make_patient()
        now = timezone.now()
        latest = Visit.objects.create(
            patient=patient,
            provider=self.liu,
            office=self.sandy,
            visit_date=now - datetime.timedelta(days=1),
            visit_type="Follow-up",
            chief_complaint="Asthma follow-up",
            assessment="Symptoms improving.",
            plan="Continue current plan.",
            patient_instructions="Use your inhaler as directed.",
            status=Visit.Status.SIGNED,
            signed_at=now - datetime.timedelta(hours=12),
        )
        Visit.objects.create(
            patient=patient,
            provider=self.liu,
            office=self.sandy,
            visit_date=now - datetime.timedelta(days=30),
            visit_type="Annual visit",
            status=Visit.Status.SIGNED,
            signed_at=now - datetime.timedelta(days=29),
        )
        Visit.objects.create(
            patient=patient,
            provider=self.liu,
            office=self.sandy,
            visit_date=now,
            visit_type="Draft visit",
            status=Visit.Status.DRAFT,
        )
        other_visit = Visit.objects.create(
            patient=other_patient,
            provider=self.liu,
            office=self.sandy,
            visit_date=now,
            visit_type="Other patient's visit",
            assessment="Private",
            status=Visit.Status.SIGNED,
            signed_at=now,
        )
        request = RequestFactory().get("/chat/")
        request.user = patient.user
        tool = make_summarize_visit_notes_tool(request)

        most_recent = tool()
        specific = tool(visit_id=latest.pk)
        other_patient_note = tool(visit_id=other_visit.pk)

        self.assertEqual([visit["visit_type"] for visit in most_recent["visits"]], ["Follow-up"])
        self.assertEqual(specific["visits"][0]["assessment"], "Symptoms improving.")
        self.assertEqual(other_patient_note, {"visits": []})

    def test_summarize_visit_notes_rechecks_authentication_before_disclosing_information(self):
        request = RequestFactory().get("/chat/")
        request.user = AnonymousUser()
        self.assertEqual(
            make_summarize_visit_notes_tool(request)(),
            {"error": "Please sign in to the patient portal to view visit-note summaries."},
        )

    def test_provider_list_shows_active_providers_with_next_slot(self):
        response = self.client.get(reverse("public:provider_list"))
        self.assertEqual(sorted(self.names(response)), ["Brooks", "Liu"])
        self.assertIsNotNone(response.context["results"][0][1])

    def test_read_doctors_returns_only_public_directory_data_for_a_problem(self):
        result = read_doctors(problem="I need help with a rash")
        self.assertFalse(result["urgent"])
        self.assertEqual(result["matched_specialty"], "dermatology")
        self.assertEqual([doctor["name"] for doctor in result["providers"]], [self.brooks.display_name])
        doctor = result["providers"][0]
        self.assertEqual(doctor["profile_url"], self.brooks.get_absolute_url())
        self.assertEqual(doctor["offices"], [self.sandy.name])
        self.assertEqual(doctor["insurance"], [])

    def test_read_doctors_flags_emergency_problem_without_a_recommendation(self):
        self.assertEqual(read_doctors(problem="I have chest pain"), {"urgent": True, "providers": []})

    def test_give_office_info_returns_public_location_list_and_detail_fields(self):
        result = give_office_info(office_name="Sandy")
        self.assertEqual([office["name"] for office in result["offices"]], [self.sandy.name])
        office = result["offices"][0]
        self.assertEqual(office["address"], self.sandy.full_address)
        self.assertEqual(office["hours"], [{"day": "Monday", "opens": "8:00 AM", "closes": "5:00 PM"}])
        self.assertEqual(office["services"], ["Primary care", "Dermatology"])
        self.assertEqual(office["parking_notes"], "Free parking is available.")
        self.assertEqual(office["accessibility_notes"], "Accessible entrance.")
        self.assertEqual(
            [provider["name"] for provider in office["providers"]],
            [self.brooks.display_name, self.liu.display_name],
        )

    def test_give_office_info_is_available_without_provider_details(self):
        result = give_office_info(office_name="sandy", include_providers=False)
        self.assertEqual(result["offices"][0]["providers"], [])

    def test_read_insurance_returns_public_care_coverage_not_a_drug_formulary(self):
        result = read_insurance(plan_name="SilverPeak")
        self.assertEqual([plan["name"] for plan in result["plans"]], [self.plan.name])
        plan = result["plans"][0]
        self.assertEqual(plan["covered_care_specialties"], [self.peds.name])
        self.assertEqual(plan["participating_providers"][0]["name"], self.liu.display_name)
        self.assertIn("formulary coverage is not available", result["medication_coverage_notice"])

    def test_read_insurance_can_filter_by_care_type(self):
        result = read_insurance(care_type="Pediatrics")
        self.assertEqual([plan["name"] for plan in result["plans"]], [self.plan.name])

    def test_request_appointment_tool_returns_only_the_button_instruction(self):
        self.assertEqual(
            request_appointment(),
            {"message": "To request an appointment, click the Request an appointment button."},
        )

    def test_provider_filters(self):
        url = reverse("public:provider_list")
        cases = {
            "specialty=pediatrics": ["Liu"],
            "office=sandy": ["Brooks", "Liu"],
            "insurance=silverpeak-ppo": ["Liu"],
            "language=Mandarin": ["Liu"],
            "accepting=1": ["Liu"],
            "telehealth=1": ["Brooks"],
            "gender=M": ["Brooks"],
            "q=grace": ["Liu"],
            "q=dermatology": ["Brooks"],
            "specialty=pediatrics&telehealth=1": [],
        }
        for query, expected in cases.items():
            with self.subTest(query=query):
                self.assertEqual(sorted(self.names(self.client.get(f"{url}?{query}"))), expected)

    def test_empty_results_message(self):
        response = self.client.get(reverse("public:provider_list") + "?q=zzz")
        self.assertContains(response, "No providers match")

    def test_provider_detail(self):
        response = self.client.get(reverse("public:provider_detail", args=["grace-liu"]))
        self.assertContains(response, "Dr. Grace Liu, MD")
        self.assertContains(response, "SilverPeak PPO")
        self.assertTrue(response.context["slots"])
        self.assertEqual(self.client.get(reverse("public:provider_detail", args=["gone-away"])).status_code, 404)

    def test_locations(self):
        self.assertContains(self.client.get(reverse("public:location_list")), "Alderwick Sandy Clinic")
        detail = self.client.get(reverse("public:location_detail", args=["sandy"]))
        self.assertContains(detail, "Grace Liu")
        self.assertEqual(self.client.get(reverse("public:location_detail", args=["nowhere"])).status_code, 404)

    def test_insurance_matrix(self):
        response = self.client.get(reverse("public:insurance"))
        plan, row = response.context["matrix"][0]
        accepted = {specialty.name: ok for specialty, ok in row}
        self.assertTrue(accepted["Pediatrics"])
        self.assertFalse(accepted["Dermatology"])

    def test_resources(self):
        listing = self.client.get(reverse("public:resource_list"))
        self.assertContains(listing, "New Patient Policy")
        self.assertNotContains(listing, "Internal memo")
        detail = self.client.get(reverse("public:resource_detail", args=["new-patients"]))
        self.assertContains(detail, "<h3>Bring</h3>", html=True)
        self.assertEqual(self.client.get(reverse("public:resource_detail", args=["internal"])).status_code, 404)

    def test_custom_404_page(self):
        response = self.client.get("/does-not-exist/")
        self.assertEqual(response.status_code, 404)
        self.assertContains(response, "couldn't find that page", status_code=404)


class AppointmentRequestFormTests(TestCase):
    @classmethod
    def setUpTestData(cls):
        cls.provider = make_provider(slug="grace-liu")

    def test_prefill_from_provider(self):
        response = self.client.get(reverse("public:request_appointment") + "?provider=grace-liu")
        form = response.context["form"]
        self.assertEqual(form.initial["preferred_provider"], self.provider)
        self.assertEqual(form.initial["preferred_specialty"], self.provider.specialty)

    def test_valid_request_is_saved_audited_and_confirmed(self):
        response = self.client.post(reverse("public:request_appointment"), request_data())
        self.assertRedirects(response, reverse("public:request_thanks"))
        request = AppointmentRequest.objects.get()
        self.assertEqual(request.source, AppointmentRequest.Source.WEBSITE)
        self.assertEqual(request.status, AppointmentRequest.Status.SUBMITTED)
        self.assertTrue(request.is_new_patient)
        self.assertTrue(AuditLog.objects.filter(action=AuditLog.Action.CREATE_APPOINTMENT_REQUEST).exists())
        thanks = self.client.get(reverse("public:request_thanks"))
        self.assertContains(thanks, request.reference)

    def test_validation_errors(self):
        tomorrow = (timezone.localdate() + datetime.timedelta(days=1)).isoformat()
        cases = {
            "no contact": request_data(email="", phone=""),
            "future birth date": request_data(date_of_birth=tomorrow),
            "no insurance": request_data(insurance_other=""),
            "no acknowledgement": request_data(acknowledge=""),
            "no reason": request_data(reason=""),
        }
        for label, data in cases.items():
            with self.subTest(case=label):
                response = self.client.post(reverse("public:request_appointment"), data)
                self.assertEqual(response.status_code, 200)
                self.assertTrue(response.context["form"].errors)
        self.assertFalse(AppointmentRequest.objects.exists())

    def test_thanks_page_requires_a_submission(self):
        self.assertRedirects(self.client.get(reverse("public:request_thanks")), reverse("public:request_appointment"))

    def test_signed_in_patients_use_the_portal_form(self):
        patient = make_patient()
        self.client.force_login(patient.user)
        response = self.client.get(reverse("public:request_appointment"))
        self.assertRedirects(response, reverse("portal:request_appointment"))

    def test_staff_can_use_public_form(self):
        self.client.force_login(make_user("front_office"))
        self.assertEqual(self.client.get(reverse("public:request_appointment")).status_code, 200)
