"""Read-only tools available to the website front-office assistant."""

import datetime

from django.db.models import Q
from django.utils import timezone

from audit.models import AuditLog
from audit.utils import log_event
from clinic.models import (
    Allergy,
    Appointment,
    InsurancePlan,
    LabResult,
    Medication,
    MessageThread,
    Office,
    Patient,
    PolicyDocument,
    Problem,
    Provider,
    Visit,
)


PROBLEM_SPECIALTY_HINTS = {
    "pediatrics": ("child", "children", "kid", "infant", "baby", "newborn", "well-child"),
    "dermatology": ("rash", "skin", "acne", "eczema", "psoriasis", "mole", "hair", "nail"),
    "sports-medicine": ("sprain", "strain", "joint", "knee", "ankle", "shoulder", "sports injury", "running"),
    "womens-health": ("pregnant", "prenatal", "contraception", "menopause", "gynecology", "women's health"),
    "internal-medicine": ("diabetes", "heart", "chronic condition", "adult primary care"),
}
EMERGENCY_TERMS = ("chest pain", "trouble breathing", "difficulty breathing", "suicide", "unconscious")


def request_appointment() -> dict:
    """Tell a visitor how to start a non-emergency appointment request.

    Returns:
        A simple, fixed instruction. This tool does not collect information,
        schedule an appointment, or access any patient data.
    """
    return {"message": "To request an appointment, click the Request an appointment button."}


def read_patient_resources() -> dict:
    """Read every public patient resource article for evidence-based answers.

    Returns the complete text of each article shown in the public Patient
    Resources section, along with its title and section location so the
    assistant can answer questions and point the visitor to its source.
    Private documents are never included.
    """
    documents = PolicyDocument.objects.filter(is_public=True)
    return {
        "resources": [
            {
                "title": document.title,
                "summary": document.summary,
                "body": document.body,
                "source_location": "Patient Resources tab",
                "effective_date": document.effective_date.isoformat(),
            }
            for document in documents
        ]
    }


def _upcoming_appointments_for_request(request):
    """Return the signed-in patient's future scheduled appointments, if authorized."""
    if not request.user.is_authenticated or not getattr(request.user, "is_patient", False):
        return {"error": "Please sign in to the patient portal to view upcoming appointments."}
    try:
        patient = request.user.patient
    except Patient.DoesNotExist:
        return {"error": "No patient record is linked to this portal account."}

    appointments = (
        patient.appointments.filter(start__gt=timezone.now(), status=Appointment.Status.SCHEDULED)
        .select_related("provider", "office", "appointment_type")
        .order_by("start")
    )
    return {
        "appointments": [
            {
                "start": timezone.localtime(appointment.start).isoformat(),
                "appointment_type": appointment.appointment_type.name,
                "reason": appointment.reason,
                "provider": appointment.provider.display_name,
                "office": appointment.office.name,
                "office_phone": appointment.office.phone,
                "status": appointment.get_status_display(),
            }
            for appointment in appointments
        ]
    }


def make_get_appointments_tool(request):
    """Create the private, request-bound Gemini tool for a portal patient."""

    def get_appointments() -> dict:
        """Get only this signed-in patient's upcoming scheduled appointments.

        This private tool is available only in a verified patient-portal session.
        It returns future scheduled appointments for that session's patient only;
        it never returns prior, cancelled, or another patient's appointments.
        """
        return _upcoming_appointments_for_request(request)

    return get_appointments


def _health_info_for_request(request, topic=""):
    """Return health-summary data only for the verified portal patient."""
    if not request.user.is_authenticated or not getattr(request.user, "is_patient", False):
        return {"error": "Please sign in to the patient portal to view health information."}
    try:
        patient = request.user.patient
    except Patient.DoesNotExist:
        return {"error": "No patient record is linked to this portal account."}

    topic = (topic or "").lower()
    include_allergies = "allerg" in topic
    include_medications = "medication" in topic or "prescription" in topic or "medicine" in topic
    include_conditions = "condition" in topic or "problem" in topic or "health" in topic
    if not topic or not (include_allergies or include_medications or include_conditions):
        include_allergies = include_medications = include_conditions = True
    log_event(request, AuditLog.Action.VIEW_OWN_RECORD, patient=patient, section="chat_health_summary")

    result = {}
    if include_allergies:
        result["allergies"] = [
            {
                "substance": allergy.substance,
                "reaction": allergy.reaction,
                "severity": allergy.get_severity_display(),
            }
            for allergy in patient.allergies.all()
        ]
    if include_conditions:
        result["health_conditions"] = [
            {
                "description": problem.description,
                "status": problem.get_status_display(),
                "onset_date": problem.onset_date.isoformat() if problem.onset_date else None,
                "resolved_date": problem.resolved_date.isoformat() if problem.resolved_date else None,
            }
            for problem in patient.problems.all()
        ]
    if include_medications:
        result["current_medications"] = [
            {
                "name": medication.name,
                "dose": medication.dose,
                "route": medication.route,
                "frequency": medication.frequency,
                "instructions": medication.instructions,
                "prescriber": medication.prescriber.display_name if medication.prescriber else None,
                "start_date": medication.start_date.isoformat() if medication.start_date else None,
            }
            for medication in patient.medications.filter(is_active=True).select_related("prescriber")
        ]
    return result


def make_get_health_info_tool(request):
    """Create the private, request-bound Gemini tool for a portal patient's health summary."""

    def get_health_info(topic: str = "") -> dict:
        """Get this signed-in patient's health-summary information.

        Use ``topic`` to limit the result to ``allergies``, ``medications``, or
        ``health conditions``. This private tool is available only in a verified
        patient-portal session and never returns information about another patient.
        It reports stored information only; do not provide diagnosis or treatment advice.
        """
        return _health_info_for_request(request, topic)

    return get_health_info


def _messages_for_request(request, thread_id=0, subject=""):
    """Return portal messages only for the verified portal patient."""
    if not request.user.is_authenticated or not getattr(request.user, "is_patient", False):
        return {"error": "Please sign in to the patient portal to view message summaries."}
    try:
        patient = request.user.patient
    except Patient.DoesNotExist:
        return {"error": "No patient record is linked to this portal account."}

    threads = patient.message_threads.prefetch_related("messages")
    try:
        thread_id = int(thread_id or 0)
    except (TypeError, ValueError):
        thread_id = 0
    if thread_id:
        threads = threads.filter(pk=thread_id)
    elif subject:
        threads = threads.filter(subject__icontains=(subject or "").strip())

    log_event(request, AuditLog.Action.VIEW_OWN_RECORD, patient=patient, section="chat_messages")
    return {
        "threads": [
            {
                "id": thread.pk,
                "subject": thread.subject,
                "category": thread.get_category_display(),
                "status": thread.get_status_display(),
                "updated_at": timezone.localtime(thread.updated_at).isoformat(),
                "messages": [
                    {
                        "sender": message.sender_name,
                        "from_patient": message.from_patient,
                        "sent_at": timezone.localtime(message.created_at).isoformat(),
                        "body": message.body,
                    }
                    for message in thread.messages.all()
                ],
            }
            for thread in threads.order_by("-updated_at")
        ]
    }


def make_summarize_messages_tool(request):
    """Create the private, request-bound Gemini tool for portal-message summaries."""

    def summarize_messages(thread_id: int = 0, subject: str = "") -> dict:
        """Get message content to summarize for this signed-in portal patient.

        Leave both arguments blank to summarize all portal-message threads. To
        summarize one thread, provide its ``thread_id`` or a distinctive portion
        of its ``subject``. This private tool only returns threads owned by the
        signed-in patient; it never exposes another patient's messages. Summarize
        the returned messages concisely without adding clinical advice.
        """
        return _messages_for_request(request, thread_id, subject)

    return summarize_messages


def _test_results_for_request(request, result_id=0, panel="", collected_on=""):
    """Return released portal test-result fields only for the verified patient."""
    if not request.user.is_authenticated or not getattr(request.user, "is_patient", False):
        return {"error": "Please sign in to the patient portal to view test-result summaries."}
    try:
        patient = request.user.patient
    except Patient.DoesNotExist:
        return {"error": "No patient record is linked to this portal account."}

    results = patient.lab_results.select_related("ordered_by")
    try:
        result_id = int(result_id or 0)
    except (TypeError, ValueError):
        result_id = 0
    if result_id:
        results = results.filter(pk=result_id)
    elif panel or collected_on:
        if panel:
            results = results.filter(panel__icontains=(panel or "").strip())
        if collected_on:
            try:
                results = results.filter(collected_on=datetime.date.fromisoformat(collected_on))
            except (TypeError, ValueError):
                return {"results": []}
    else:
        latest = results.first()
        if latest is None:
            return {"results": []}
        results = results.filter(
            collected_on=latest.collected_on,
            panel=latest.panel,
            ordered_by=latest.ordered_by,
        )

    result_list = list(results.order_by("-collected_on", "panel", "test_name"))
    log_event(request, AuditLog.Action.VIEW_OWN_RECORD, patient=patient, section="chat_test_results")
    return {
        "results": [
            {
                "id": result.pk,
                "panel": result.panel,
                "collected_on": result.collected_on.isoformat(),
                "ordered_by": result.ordered_by.display_name if result.ordered_by else None,
                "test_name": result.test_name,
                "value": result.value,
                "unit": result.unit,
                "reference_range": result.reference_range,
                "flag": result.get_flag_display(),
            }
            for result in result_list
        ]
    }


def make_summarize_test_results_tool(request):
    """Create the private, request-bound Gemini tool for portal test-result summaries."""

    def summarize_test_results(result_id: int = 0, panel: str = "", collected_on: str = "") -> dict:
        """Get test results to summarize for this signed-in portal patient.

        With no arguments, this returns the most recently collected test-result
        panel. To select the patient's own prior result, provide a ``result_id``
        or a ``panel`` and optional ISO ``collected_on`` date (YYYY-MM-DD). This
        tool only returns results owned by the signed-in patient. Summarize the
        stored values and flags without interpreting them or giving medical advice.
        """
        return _test_results_for_request(request, result_id, panel, collected_on)

    return summarize_test_results


def _visit_notes_for_request(request, visit_id=0, visit_type="", visit_date=""):
    """Return signed portal visit notes only for the verified patient."""
    if not request.user.is_authenticated or not getattr(request.user, "is_patient", False):
        return {"error": "Please sign in to the patient portal to view visit-note summaries."}
    try:
        patient = request.user.patient
    except Patient.DoesNotExist:
        return {"error": "No patient record is linked to this portal account."}

    visits = patient.visits.filter(status=Visit.Status.SIGNED).select_related("provider", "office")
    try:
        visit_id = int(visit_id or 0)
    except (TypeError, ValueError):
        visit_id = 0
    if visit_id:
        visits = visits.filter(pk=visit_id)
    elif visit_type or visit_date:
        if visit_type:
            visits = visits.filter(visit_type__icontains=(visit_type or "").strip())
        if visit_date:
            try:
                visits = visits.filter(visit_date__date=datetime.date.fromisoformat(visit_date))
            except (TypeError, ValueError):
                return {"visits": []}
    else:
        latest = visits.first()
        if latest is None:
            return {"visits": []}
        visits = visits.filter(pk=latest.pk)

    visit_list = list(visits.order_by("-visit_date"))
    for visit in visit_list:
        log_event(request, AuditLog.Action.VIEW_VISIT, patient=patient, target=visit, section="chat_visit_notes")
    return {
        "visits": [
            {
                "id": visit.pk,
                "visit_date": timezone.localtime(visit.visit_date).isoformat(),
                "visit_type": visit.visit_type,
                "provider": visit.provider.display_name,
                "office": visit.office.name if visit.office else None,
                "after_visit_summary": visit.patient_instructions,
                "vitals": {
                    "blood_pressure": visit.blood_pressure or None,
                    "heart_rate": visit.heart_rate,
                    "temperature_f": str(visit.temperature_f) if visit.temperature_f is not None else None,
                    "weight_lb": str(visit.weight_lb) if visit.weight_lb is not None else None,
                    "bmi": visit.bmi,
                },
                "reason_for_visit": visit.chief_complaint,
                "assessment": visit.assessment,
                "plan": visit.plan,
                "signed_at": timezone.localtime(visit.signed_at).isoformat() if visit.signed_at else None,
            }
            for visit in visit_list
        ]
    }


def make_summarize_visit_notes_tool(request):
    """Create the private, request-bound Gemini tool for portal visit-note summaries."""

    def summarize_visit_notes(visit_id: int = 0, visit_type: str = "", visit_date: str = "") -> dict:
        """Get a signed visit note to summarize for this signed-in portal patient.

        With no arguments, this returns the patient's most recent signed visit
        note. To select one of their own earlier notes, provide a ``visit_id`` or
        a ``visit_type`` and optional ISO ``visit_date`` (YYYY-MM-DD). It never
        returns draft notes or another patient's notes. Summarize the stored note
        without adding interpretations, diagnoses, or treatment advice.
        """
        return _visit_notes_for_request(request, visit_id, visit_type, visit_date)

    return summarize_visit_notes

def _specialty_from_problem(problem):
    """Map clear directory-routing terms to one public specialty slug."""
    normalized = problem.lower()
    for specialty, terms in PROBLEM_SPECIALTY_HINTS.items():
        if any(term in normalized for term in terms):
            return specialty
    return ""


def read_doctors(
    problem: str = "",
    specialty: str = "",
    accepting_new_patients: bool = False,
    telehealth: bool = False,
    limit: int = 30,
) -> dict:
    """Read public provider-directory entries to help match a visitor with a doctor.

    Args:
        problem: A brief, non-emergency reason for seeking care. This is used only
            to find a relevant public specialty; it is not stored.
        specialty: An optional specialty name, such as ``Dermatology``.
        accepting_new_patients: When true, return only providers accepting new patients.
        telehealth: When true, return only providers offering video visits.
        limit: Maximum number of providers to return, from 1 to 30. The default
            covers all three pages of the public provider directory.

    Returns:
        Public provider-list and provider-detail fields only. It never reads a
        patient record, appointments, messages, or any other private data.
    """
    problem = (problem or "").strip()
    specialty = (specialty or "").strip()
    if any(term in problem.lower() for term in EMERGENCY_TERMS):
        return {"urgent": True, "providers": []}

    specialty_hint = specialty or _specialty_from_problem(problem)
    providers = Provider.objects.filter(is_active=True).select_related("specialty").prefetch_related(
        "offices", "insurance_plans"
    )
    if specialty_hint:
        providers = providers.filter(
            Q(specialty__name__icontains=specialty_hint) | Q(specialty__slug__icontains=specialty_hint)
        )
    if accepting_new_patients:
        providers = providers.filter(accepting_new_patients=True)
    if telehealth:
        providers = providers.filter(offers_telehealth=True)

    try:
        limit = max(1, min(int(limit), 30))
    except (TypeError, ValueError):
        limit = 5

    return {
        "urgent": False,
        "matched_specialty": specialty_hint or None,
        "providers": [
            {
                "name": provider.display_name,
                "specialty": provider.specialty.name,
                "title": provider.title,
                "bio": provider.bio,
                "accepting_new_patients": provider.accepting_new_patients,
                "offers_telehealth": provider.offers_telehealth,
                "languages": provider.language_list,
                "offices": [office.name for office in provider.offices.all()],
                "insurance": [plan.name for plan in provider.insurance_plans.all()],
                "profile_url": provider.get_absolute_url(),
            }
            for provider in providers.order_by("last_name", "first_name")[:limit]
        ],
    }


def give_office_info(office_name: str = "", include_providers: bool = True, limit: int = 5) -> dict:
    """Read public location information for one or more Alderwick offices.

    Args:
        office_name: A location name, city, or office slug, such as ``Sandy`` or
            ``virtual-care``. Leave empty to list the available locations.
        include_providers: Include the public provider names and specialties at
            each matched location.
        limit: Maximum number of locations to return, from 1 to 10.

    Returns:
        Public location-list and location-detail fields only: address, contact
        information, hours, services, parking, accessibility, and providers.
        It never reads patient appointments, patient records, or any private data.
    """
    office_name = (office_name or "").strip()
    try:
        limit = max(1, min(int(limit), 10))
    except (TypeError, ValueError):
        limit = 5

    offices = Office.objects.prefetch_related("hours", "providers__specialty")
    if office_name:
        offices = offices.filter(
            Q(name__icontains=office_name) | Q(slug__icontains=office_name) | Q(city__icontains=office_name)
        )

    def public_hours(office):
        return [
            {
                "day": hours.get_weekday_display(),
                "opens": hours.opens.strftime("%-I:%M %p"),
                "closes": hours.closes.strftime("%-I:%M %p"),
            }
            for hours in office.hours.all()
        ]

    return {
        "offices": [
            {
                "name": office.name,
                "address": office.full_address,
                "phone": office.phone,
                "fax": office.fax or None,
                "is_virtual": office.is_virtual,
                "description": office.description,
                "services": office.service_list,
                "parking_notes": office.parking_notes or None,
                "accessibility_notes": office.accessibility_notes or None,
                "hours": public_hours(office),
                "providers": [
                    {
                        "name": provider.display_name,
                        "specialty": provider.specialty.name,
                        "accepting_new_patients": provider.accepting_new_patients,
                        "profile_url": provider.get_absolute_url(),
                    }
                    for provider in office.providers.filter(is_active=True).order_by("last_name", "first_name")
                ]
                if include_providers
                else [],
                "location_url": office.get_absolute_url(),
            }
            for office in offices[:limit]
        ]
    }


def read_insurance(plan_name: str = "", care_type: str = "", limit: int = 10) -> dict:
    """Read public insurance-network information for Alderwick Family Health.

    Args:
        plan_name: Optional plan, carrier, or plan code, such as ``SilverPeak``.
        care_type: Optional care specialty, such as ``Pediatrics`` or
            ``Dermatology``. This filters to plans accepted by active providers
            in that specialty.
        limit: Maximum number of plans to return, from 1 to 20.

    Returns:
        Public insurance-page information: accepted plans, plan type, member
        services phone, covered care specialties, and participating providers.
        Prescription-drug formulary data is not stored by this application, so
        this tool explicitly directs medication-coverage questions to the carrier.
    """
    plan_name = (plan_name or "").strip()
    care_type = (care_type or "").strip()
    try:
        limit = max(1, min(int(limit), 20))
    except (TypeError, ValueError):
        limit = 10

    plans = InsurancePlan.objects.filter(is_active=True).prefetch_related("providers__specialty")
    if plan_name:
        plans = plans.filter(
            Q(name__icontains=plan_name) | Q(code__icontains=plan_name) | Q(carrier__icontains=plan_name)
        )
    if care_type:
        plans = plans.filter(
            Q(providers__specialty__name__icontains=care_type) | Q(providers__specialty__slug__icontains=care_type),
            providers__is_active=True,
        ).distinct()

    return {
        "medication_coverage_notice": (
            "Prescription-drug and formulary coverage is not available in this public directory. "
            "Confirm medication coverage, prior authorization, copays, and deductibles with the insurance carrier."
        ),
        "plans": [
            {
                "name": plan.name,
                "code": plan.code,
                "carrier": plan.carrier,
                "plan_type": plan.get_plan_type_display(),
                "member_services_phone": plan.member_services_phone or None,
                "covered_care_specialties": sorted(
                    {provider.specialty.name for provider in plan.providers.filter(is_active=True)}
                ),
                "participating_providers": [
                    {
                        "name": provider.display_name,
                        "specialty": provider.specialty.name,
                        "profile_url": provider.get_absolute_url(),
                    }
                    for provider in plan.providers.filter(is_active=True).order_by("last_name", "first_name")
                ],
            }
            for plan in plans.order_by("name")[:limit]
        ],
    }
