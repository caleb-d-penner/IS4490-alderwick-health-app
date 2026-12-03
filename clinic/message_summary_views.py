import time

from django.shortcuts import render

from aiops.models import AIUsageEvent
from aiops.telemetry import record_usage

from . import gemini
from .message_summaries import MessageSummaryError, group_thread_summaries, summarize_threads


def message_summary_report(request, threads, *, template_name, thread_url_name, surface):
    started = time.monotonic()
    threads = list(threads.select_related("assigned_provider").prefetch_related("messages"))
    report_groups = []
    error = None
    report_generated = False

    # Initialize urgency counters.
    urgency_counts = {
        "emergency": 0,
        "urgent": 0,
        "uncertain": 0,
        "routine": 0,
    }

    if request.method == "POST":
        outcomes = AIUsageEvent.Outcome
        try:
            summaries = summarize_threads(threads)
        except gemini.GeminiError as exc:
            outcome = outcomes.MODEL_ERROR
            error = str(exc)
        except MessageSummaryError as exc:
            outcome = outcomes.INVALID_OUTPUT
            error = str(exc)
        else:
            report_groups = group_thread_summaries(threads, summaries)

            # Count conversations by their validated AI urgency labels.
            for summary in summaries.values():
                urgency_counts[summary["urgency"]] += 1

            report_generated = True
            outcome = outcomes.SUCCESS if threads else outcomes.NO_SOURCES
        record_usage(request, surface, outcome, started)

    return render(
        request,
        template_name,
        {
            "error": error,
            "report_generated": report_generated,
            "report_groups": report_groups,
            "thread_count": len(threads),
            "thread_url_name": thread_url_name,
            "urgency_counts": urgency_counts,
        },
    )
