import json
import re
import time

from django.core.paginator import Paginator
from django.db.models import Count, Q
from django.http import JsonResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.views.decorators.http import require_POST
from django.utils import timezone

from audit.models import AuditLog
from audit.utils import log_event
from aiops.models import AIUsageEvent
from aiops.telemetry import record_usage
from clinic.models import InsurancePlan, Office, PolicyDocument, Provider, Specialty
from clinic.services import available_slots, next_available_slot
from clinic import gemini

from .chat_tools import (
    give_office_info,
    make_get_appointments_tool,
    make_get_health_info_tool,
    make_summarize_messages_tool,
    make_summarize_test_results_tool,
    make_summarize_visit_notes_tool,
    read_doctors,
    read_insurance,
    read_patient_resources,
    request_appointment as request_appointment_tool,
)
from .forms import AppointmentRequestForm


PUBLIC_RECORDS_RESPONSE = (
    "For privacy, I can’t access, confirm, or discuss anyone’s private medical or account information here. "
    "Please sign in to the patient portal to view your own information, or call the office for help."
)

# This application-level guard ensures an unauthenticated request involving a
# patient record is not sent to the AI service merely for it to refuse.
PRIVATE_RECORD_REQUEST = re.compile(
    r"\b(?:record(?:s)?|chart|medical\s+(?:history|record(?:s)?|information)|"
    r"lab(?:s|\s+result(?:s)?)?|test\s+result(?:s)?|diagnos(?:is|es)|medication(?:s)?|"
    r"prescription(?:s)?|allerg(?:y|ies)|visit\s+note(?:s)?|"
    r"(?:my|mine|their|his|her)\s+(?:appointment(?:s)?|billing|balance|insurance|account))\b",
    re.IGNORECASE,
)


def has_patient_portal_session(request):
    """True only for a signed-in patient, never for staff or another user role."""
    return request.user.is_authenticated and getattr(request.user, "is_patient", False)


def chat_system_instruction(*, patient_portal_session):
    """Return the role and privacy rules for the website front-office agent."""
    access_rule = (
        "The visitor is signed in to their patient portal. Use the private get_appointments tool only when they ask "
        "about their upcoming appointments. It returns only that signed-in patient's future scheduled appointments. "
        "Do not use it for past, cancelled, or another patient's appointments. Use the private get_health_info tool "
        "only for their health-summary information, including stored medications, allergies, and health conditions. "
        "Use the private summarize_messages tool only to summarize their portal-message threads, either all threads "
        "or one requested thread. Use the private summarize_test_results tool only to summarize their portal test "
        "results: by default it returns the most recent result panel, or it can select one of their own results. Do "
        "not interpret results or give medical advice. Use the private summarize_visit_notes tool only to summarize "
        "their signed portal visit notes: by default it returns their most recent note, or it can select one of their own "
        "earlier notes. Never use any private tool for another patient. You do not have access to their chart beyond these "
        "tools and must not invent, infer, repeat, or disclose other patient-specific details."
        if patient_portal_session
        else "The visitor is not signed in to the patient portal. Never disclose, confirm, infer, summarize, or "
        "repeat any patient's private medical, appointment, billing, insurance, or account information. This "
        "includes information the visitor supplies in their message. Direct them to sign in to view their own "
        "information or call the office."
    )
    return f"""You are Alderwick Family Health's front-office assistant. Help with general, non-clinical office
questions: finding providers, locations, hours, appointment requests, accepted insurance, public patient resources,
and how to use the patient portal. Be concise, warm, and accurate. {access_rule}

Do not diagnose, provide treatment advice, interpret symptoms, or perform clinical triage. Do not ask for identifying,
health, or account details. To help someone find a provider, use the read_doctors tool: it contains the same public
directory information shown on the provider list and provider profile pages. You may explain that a provider is a
directory match for a stated concern, but it is not medical advice. For urgent or emergency symptoms, tell the visitor
to call 911 or seek emergency care; do not recommend a provider. If a question needs staff help, suggest calling
Alderwick Family Health or requesting an appointment. Never claim to have booked an appointment, changed an account,
or accessed a patient record. Use the give_office_info tool for questions about locations, office hours, contact
information, services, parking, accessibility, or which providers work at an office. It contains only the same public
information shown on the location list and location detail pages. Use the read_insurance tool for questions about
accepted insurance, participating providers, and care specialties. It does not contain prescription-drug formulary
coverage; direct questions about medication coverage, copays, deductibles, or prior authorization to the carrier. For
questions about patient resources, use read_patient_resources and base your answer only on its article text. Summarize
the relevant findings in plain language, then include the article title and tell the visitor they can find it in the
Patient Resources tab. Do not provide a URL or add clinical advice. For an appointment request, use the
request_appointment tool and give its response exactly; do not claim the appointment is booked or ask for private
details."""


def home(request):
    specialties = Specialty.objects.annotate(provider_count=Count("providers")).order_by("name")
    offices = Office.objects.prefetch_related("hours")
    context = {
        "specialties": specialties,
        "offices": offices,
        "resources": PolicyDocument.objects.filter(is_public=True)[:4],
        "provider_count": Provider.objects.filter(is_active=True).count(),
        "accepting_count": Provider.objects.filter(is_active=True, accepting_new_patients=True).count(),
    }
    return render(request, "public/home.html", context)


@require_POST
def website_chat(request):
    """Provide a front-office response without exposing private portal data or the API key."""
    try:
        payload = json.loads(request.body)
    except (json.JSONDecodeError, UnicodeDecodeError):
        return JsonResponse({"error": "Please send a valid message."}, status=400)
    if not isinstance(payload, dict):
        return JsonResponse({"error": "Please send a valid message."}, status=400)

    message = str(payload.get("message", "")).strip()
    if not message:
        return JsonResponse({"error": "Please enter a message."}, status=400)
    if len(message) > 1200:
        return JsonResponse({"error": "Please keep your message to 1,200 characters or fewer."}, status=400)

    started = time.monotonic()
    patient_portal_session = has_patient_portal_session(request)
    surface = AIUsageEvent.Surface.PATIENT_CHAT if patient_portal_session else AIUsageEvent.Surface.PUBLIC_CHAT
    outcomes = AIUsageEvent.Outcome
    if not patient_portal_session and PRIVATE_RECORD_REQUEST.search(message):
        record_usage(request, surface, outcomes.PRIVACY_REDIRECT, started)
        return JsonResponse({"reply": PUBLIC_RECORDS_RESPONSE})

    try:
        tools = [read_doctors, give_office_info, read_insurance, read_patient_resources, request_appointment_tool]
        if patient_portal_session:
            tools.append(make_get_appointments_tool(request))
            tools.append(make_get_health_info_tool(request))
            tools.append(make_summarize_messages_tool(request))
            tools.append(make_summarize_test_results_tool(request))
            tools.append(make_summarize_visit_notes_tool(request))
        reply = gemini.generate_text(
            message,
            system_instruction=chat_system_instruction(patient_portal_session=patient_portal_session),
            tools=tools,
        )
    except gemini.GeminiError:
        record_usage(request, surface, outcomes.MODEL_ERROR, started)
        return JsonResponse(
            {"error": "The assistant is unavailable right now. Please call us or try again shortly."}, status=503
        )

    reply = reply.strip()
    record_usage(request, surface, outcomes.SUCCESS if reply else outcomes.INVALID_OUTPUT, started)
    return JsonResponse({"reply": reply or "I’m sorry, I couldn’t generate a response. Please try again."})


def _all_languages():
    languages = set()
    for value in Provider.objects.filter(is_active=True).values_list("languages", flat=True):
        languages.update(lang.strip() for lang in value.split(",") if lang.strip())
    return sorted(languages)


def provider_list(request):
    params = request.GET
    providers = Provider.objects.filter(is_active=True).select_related("specialty").prefetch_related("offices")
    query = params.get("q", "").strip()
    if query:
        providers = providers.filter(
            Q(first_name__icontains=query) | Q(last_name__icontains=query) | Q(specialty__name__icontains=query)
        )
    if params.get("specialty"):
        providers = providers.filter(specialty__slug=params["specialty"])
    if params.get("office"):
        providers = providers.filter(offices__slug=params["office"])
    if params.get("insurance"):
        providers = providers.filter(insurance_plans__code=params["insurance"])
    if params.get("language"):
        providers = providers.filter(languages__icontains=params["language"])
    if params.get("gender"):
        providers = providers.filter(gender=params["gender"])
    if params.get("accepting"):
        providers = providers.filter(accepting_new_patients=True)
    if params.get("telehealth"):
        providers = providers.filter(offers_telehealth=True)
    providers = providers.distinct().order_by("last_name", "first_name")

    page = Paginator(providers, 10).get_page(params.get("page"))
    now = timezone.now()
    results = [(provider, next_available_slot(provider, now=now)) for provider in page]
    context = {
        "page": page,
        "results": results,
        "total": providers.count(),
        "filters": params,
        "specialties": Specialty.objects.all(),
        "offices": Office.objects.all(),
        "plans": InsurancePlan.objects.filter(is_active=True),
        "languages": _all_languages(),
        "gender_choices": Provider.Gender.choices,
    }
    return render(request, "public/provider_list.html", context)


def provider_detail(request, slug):
    provider = get_object_or_404(
        Provider.objects.select_related("specialty").prefetch_related("offices", "insurance_plans"),
        slug=slug,
        is_active=True,
    )
    now = timezone.now()
    slots = available_slots(provider, timezone.localdate(), days=21, now=now, limit=8)
    schedule = provider.schedule_blocks.select_related("office").order_by("weekday", "start_time")
    days = {}
    for block in schedule:
        days.setdefault(block.get_weekday_display(), set()).add(block.office.name)
    context = {
        "provider": provider,
        "slots": slots,
        "schedule_days": [(day, sorted(offices)) for day, offices in days.items()],
    }
    return render(request, "public/provider_detail.html", context)


def location_list(request):
    offices = Office.objects.prefetch_related("hours").annotate(provider_count=Count("providers"))
    return render(request, "public/location_list.html", {"offices": offices})


def location_detail(request, slug):
    office = get_object_or_404(Office.objects.prefetch_related("hours"), slug=slug)
    providers = office.providers.filter(is_active=True).select_related("specialty")
    return render(request, "public/location_detail.html", {"office": office, "providers": providers})


def insurance_list(request):
    plans = InsurancePlan.objects.filter(is_active=True).annotate(provider_count=Count("providers"))
    specialties = Specialty.objects.all()
    matrix = []
    for plan in plans:
        accepted = set(
            plan.providers.filter(is_active=True).values_list("specialty__name", flat=True).distinct()
        )
        matrix.append((plan, [(s, s.name in accepted) for s in specialties]))
    return render(request, "public/insurance.html", {"matrix": matrix, "specialties": specialties})


def resource_list(request):
    documents = PolicyDocument.objects.filter(is_public=True)
    groups = {}
    for doc in documents:
        groups.setdefault(doc.get_category_display(), []).append(doc)
    return render(request, "public/resource_list.html", {"groups": groups.items()})


def resource_detail(request, slug):
    document = get_object_or_404(PolicyDocument, slug=slug, is_public=True)
    others = PolicyDocument.objects.filter(is_public=True).exclude(pk=document.pk)
    return render(request, "public/resource_detail.html", {"document": document, "others": others})


def request_appointment(request):
    if request.user.is_authenticated and getattr(request.user, "is_patient", False):
        return redirect("portal:request_appointment")
    initial = {}
    for field, model, lookup in (
        ("preferred_provider", Provider, "slug"),
        ("preferred_specialty", Specialty, "slug"),
        ("preferred_office", Office, "slug"),
    ):
        key = field.replace("preferred_", "")
        if request.GET.get(key):
            initial[field] = model.objects.filter(**{lookup: request.GET[key]}).first()
    if initial.get("preferred_provider") and not initial.get("preferred_specialty"):
        initial["preferred_specialty"] = initial["preferred_provider"].specialty

    form = AppointmentRequestForm(request.POST or None, initial=initial)
    if request.method == "POST" and form.is_valid():
        appointment_request = form.save()
        log_event(request, AuditLog.Action.CREATE_APPOINTMENT_REQUEST, target=appointment_request, source="website")
        request.session["last_request_reference"] = appointment_request.reference
        return redirect("public:request_thanks")
    return render(request, "public/request_appointment.html", {"form": form})


def request_thanks(request):
    reference = request.session.get("last_request_reference")
    if not reference:
        return redirect("public:request_appointment")
    return render(request, "public/request_thanks.html", {"reference": reference})


def permission_denied(request, exception=None):
    return render(request, "403.html", status=403)


def page_not_found(request, exception=None):
    return render(request, "404.html", status=404)
