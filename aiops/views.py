import datetime
from collections import Counter, defaultdict
from statistics import median

from django.shortcuts import render
from django.utils import timezone
from django.views.decorators.cache import never_cache
from django.views.decorators.http import require_GET

from accounts.decorators import role_required
from accounts.models import User

from .models import AIUsageEvent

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
