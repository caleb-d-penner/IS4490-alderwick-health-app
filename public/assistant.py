import re

from aiops.models import AIUsageEvent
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


CHAT_MESSAGE_LIMIT = 1200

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


def assistant_response(message, *, patient_request=None):
    """Return the visible response text and its outcome for one assistant request."""
    outcomes = AIUsageEvent.Outcome
    if patient_request is None and PRIVATE_RECORD_REQUEST.search(message):
        return PUBLIC_RECORDS_RESPONSE, outcomes.PRIVACY_REDIRECT

    tools = [read_doctors, give_office_info, read_insurance, read_patient_resources, request_appointment_tool]
    if patient_request is not None:
        tools.extend([
            make_get_appointments_tool(patient_request),
            make_get_health_info_tool(patient_request),
            make_summarize_messages_tool(patient_request),
            make_summarize_test_results_tool(patient_request),
            make_summarize_visit_notes_tool(patient_request),
        ])
    try:
        reply = gemini.generate_text(
            message,
            system_instruction=chat_system_instruction(patient_portal_session=patient_request is not None),
            tools=tools,
        )
    except gemini.GeminiError:
        return "The assistant is unavailable right now. Please call us or try again shortly.", outcomes.MODEL_ERROR

    reply = reply.strip()
    if not reply:
        return "I’m sorry, I couldn’t generate a response. Please try again.", outcomes.INVALID_OUTPUT
    return reply, outcomes.SUCCESS
