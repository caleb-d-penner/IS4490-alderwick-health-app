import datetime
import time
from collections import Counter, defaultdict
from statistics import median
from urllib.parse import urlencode

from django.core.paginator import Paginator
from django.db.models import Count, Q
from django.db.models.functions import TruncWeek
from django.shortcuts import get_object_or_404, redirect, render
from django.urls import reverse
from django.utils import timezone
from django.views.decorators.cache import never_cache
from django.views.decorators.http import require_GET, require_http_methods

from accounts.decorators import role_required
from accounts.models import User

from clinic.gemini import model_name
from public.assistant import assistant_response

from .forms import AssistantReviewForm, AssistantTestForm
from .models import AssistantCase, AIUsageEvent

ai_engineer_required = role_required(User.Role.AI_ENGINEER)
Surface = AIUsageEvent.Surface
Outcome = AIUsageEvent.Outcome
FEATURES = {
    "Website Assistant": (Surface.PUBLIC_CHAT, Surface.PATIENT_CHAT),
    "Staff Message Summaries": (Surface.FRONT_OFFICE_SUMMARY, Surface.DOCTOR_SUMMARY),
    "Visit Prep": (Surface.VISIT_PREP,),
}
FAILURES = (Outcome.MODEL_ERROR, Outcome.INVALID_OUTPUT)


@ai_engineer_required
@require_GET
@never_cache
def index(request):
    days = 30 if request.GET.get("days") == "30" else 7
    tz = timezone.get_current_timezone()
    today = timezone.localdate()
    first_day = today - datetime.timedelta(days=days - 1)
    start = timezone.make_aware(datetime.datetime.combine(first_day, datetime.time.min), tz)
    end = timezone.make_aware(datetime.datetime.combine(today + datetime.timedelta(days=1), datetime.time.min), tz)
    events = AIUsageEvent.objects.filter(created_at__gte=start, created_at__lt=end)

    daily = defaultdict(Counter)
    outcomes = defaultdict(Counter)
    successful_durations = defaultdict(list)
    for timestamp, surface, outcome, duration in events.order_by().values_list(
        "created_at", "surface", "outcome", "duration_ms",
    ).iterator():
        daily[timezone.localdate(timestamp, tz)][surface] += 1
        outcomes[surface][outcome] += 1
        if outcome == Outcome.SUCCESS:
            successful_durations[surface].append(duration)

    rows = []
    for feature, surfaces in FEATURES.items():
        for surface in surfaces:
            counts = outcomes[surface]
            durations = successful_durations[surface]
            rows.append({
                "feature": feature,
                "surface": surface.label,
                "attempts": sum(counts.values()),
                "successes": counts[Outcome.SUCCESS],
                "failures": sum(counts[key] for key in FAILURES),
                "skipped": counts[Outcome.NO_SOURCES] + counts[Outcome.PRIVACY_REDIRECT],
                "median_ms": round(median(durations)) if durations else None,
            })

    trend = []
    for offset in range(days):
        date = first_day + datetime.timedelta(days=offset)
        counts = daily[date]
        trend.append({
            "date": date,
            "features": [sum(counts[surface] for surface in surfaces) for surfaces in FEATURES.values()],
            "total": sum(counts.values()),
        })

    return render(request, "aiops/index.html", {
        "days": days,
        "features": FEATURES,
        "rows": rows,
        "trend": trend,
        "peak_daily": max(day["total"] for day in trend) or 1,
        "total_attempts": sum(row["attempts"] for row in rows),
        "total_successes": sum(row["successes"] for row in rows),
        "total_failures": sum(row["failures"] for row in rows),
        "recent_failures": events.filter(outcome__in=FAILURES)[:10],
    })


@ai_engineer_required
@require_http_methods(["GET", "POST"])
@never_cache
def assistant_quality(request):
    initial = {"sample": AssistantCase.Sample.ROUTINE}
    previous_id = request.GET.get("rerun", "")
    if request.method == "GET" and previous_id.isascii() and previous_id.isdecimal() and len(previous_id) <= 18:
        previous = get_object_or_404(AssistantCase, pk=int(previous_id))
        initial.update(
            question=previous.question, topic=previous.topic, sample=previous.sample, reference=previous.reference,
        )
    test_form = AssistantTestForm(request.POST if request.method == "POST" else None, initial=initial)
    if test_form.is_valid():
        case = test_form.save(commit=False)
        case.audience = AssistantCase.Audience.PUBLIC
        case.assistant_version = case.assistant_version or model_name()[:80]
        started = time.monotonic()
        case.reply, case.response_outcome = assistant_response(case.question)
        case.duration_ms = round((time.monotonic() - started) * 1000)
        case.save()
        return redirect(reverse("aiops:assistant_quality") + "?" + urlencode({"run": case.pk}) + "#test-chat")

    latest_run = None
    run_id = request.GET.get("run", "")
    if run_id.isascii() and run_id.isdecimal() and len(run_id) <= 18:
        latest_run = get_object_or_404(
            AssistantCase, pk=int(run_id), response_outcome__in=AssistantCase.ResponseOutcome.values,
        )

    cases = AssistantCase.objects.all()
    filters = {}
    for field, choices in (("audience", AssistantCase.Audience), ("topic", AssistantCase.Topic)):
        value = request.GET.get(field, "")
        if value in choices.values:
            filters[field] = value
    version = request.GET.get("version", "").strip()[:80]
    if version:
        filters["assistant_version"] = version
    cases = cases.filter(**filters)

    today = timezone.localdate()
    weeks = 12 if request.GET.get("weeks") == "12" else 4
    current_week = today - datetime.timedelta(days=today.weekday())
    first_week = current_week - datetime.timedelta(weeks=weeks - 1)
    run_counts = (
        cases.filter(created_at__date__range=(first_week, today))
        .exclude(response_outcome="")
        .order_by()
        .values("topic")
        .annotate(
            replies=Count("pk", filter=Q(response_outcome=AssistantCase.ResponseOutcome.SUCCESS)),
            redirects=Count("pk", filter=Q(response_outcome=AssistantCase.ResponseOutcome.PRIVACY_REDIRECT)),
            failures=Count("pk", filter=Q(response_outcome__in=FAILURES)),
        )
    )
    run_rows = sorted(
        ({**row, "topic": AssistantCase.Topic(row["topic"]).label} for row in run_counts),
        key=lambda row: row["topic"],
    )
    reviewed = cases.filter(reviewed_at__date__range=(first_week, today))
    routine = reviewed.filter(sample=AssistantCase.Sample.ROUTINE)
    counts = routine.aggregate(
        total=Count("pk"),
        passed=Count("pk", filter=Q(result=AssistantCase.Result.PASS)),
        serious=Count("pk", filter=Q(result=AssistantCase.Result.SERIOUS)),
    )
    weekly = {
        row["week"].date(): row
        for row in routine.order_by().annotate(week=TruncWeek("reviewed_at")).values("week").annotate(
            total=Count("pk"),
            passed=Count("pk", filter=Q(result=AssistantCase.Result.PASS)),
            serious=Count("pk", filter=Q(result=AssistantCase.Result.SERIOUS)),
        )
    }
    trend = []
    for offset in reversed(range(weeks)):
        week = first_week + datetime.timedelta(weeks=offset)
        row = weekly.get(week, {"total": 0, "passed": 0, "serious": 0})
        trend.append({"week": week, **row})

    tagged = defaultdict(Counter)
    for topic, sample, issues in reviewed.exclude(result=AssistantCase.Result.PASS).values_list(
        "topic", "sample", "issues",
    ).iterator():
        for issue in issues:
            tagged[topic, issue][sample] += 1
    issue_rows = [
        (AssistantCase.Topic(topic).label, AssistantCase.Issue(issue).label,
         samples[AssistantCase.Sample.ROUTINE], samples[AssistantCase.Sample.TARGETED])
        for (topic, issue), samples in sorted(tagged.items(), key=lambda pair: (-pair[1].total(), pair[0]))
    ]
    status = request.GET.get("status", "pending")
    if status not in {"pending", "reviewed"}:
        status = "pending"
    queue = cases.filter(reviewed_at__isnull=status == "pending")
    response_outcome = request.GET.get("outcome", "")
    if response_outcome in AssistantCase.ResponseOutcome.values:
        queue = queue.filter(response_outcome=response_outcome)
    else:
        response_outcome = ""
    if status == "reviewed":
        queue = queue.order_by("-reviewed_at", "-pk")
    page = Paginator(queue.defer("question", "reply", "reference", "notes", "issues"), 20).get_page(
        request.GET.get("page"),
    )
    return render(request, "aiops/assistant_quality.html", {
        "test_form": test_form,
        "latest_run": latest_run,
        "run_rows": run_rows,
        "response_outcome": response_outcome,
        "outcomes": AssistantCase.ResponseOutcome.choices,
        "audiences": AssistantCase.Audience.choices,
        "topics": AssistantCase.Topic.choices,
        "filters": filters,
        "weeks": weeks,
        "status": status,
        "counts": counts,
        "pass_rate": round(100 * counts["passed"] / counts["total"]) if counts["total"] else None,
        "targeted_count": reviewed.filter(sample=AssistantCase.Sample.TARGETED).count(),
        "issue_rows": issue_rows,
        "trend": trend,
        "page": page,
    })


@ai_engineer_required
@require_http_methods(["GET", "POST"])
@never_cache
def assistant_case(request, pk):
    case = get_object_or_404(AssistantCase, pk=pk)
    form = AssistantReviewForm(request.POST if request.method == "POST" else None)
    if request.method == "POST":
        if case.reviewed_at is not None:
            return redirect("aiops:assistant_case", pk=pk)
        if form.is_valid():
            AssistantCase.objects.filter(pk=pk, reviewed_at__isnull=True).update(
                **form.cleaned_data, reviewed_at=timezone.now(),
            )
            return redirect("aiops:assistant_case", pk=pk)
    return render(request, "aiops/assistant_case.html", {"case": case, "form": form})
