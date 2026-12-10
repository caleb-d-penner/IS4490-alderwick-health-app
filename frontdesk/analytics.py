from collections import defaultdict
from datetime import datetime, time, timedelta
from itertools import groupby
from statistics import median

from django.db.models import Count, Q
from django.db.models.functions import TruncDate
from django.utils import timezone

from clinic.models import Appointment, AppointmentRequest, Message, MessageThread, Provider


CHART_COLORS = ("#0f6864", "#d9822b", "#b44b45", "#47729a", "#6e7c39")


def _chart_data(dates, series_values):
    values = [value for _, series, _ in series_values for value in series if value is not None]
    maximum = max(values, default=0) or 1
    last_x = 800
    first_x = 52
    chart_bottom = 180
    chart_height = 150
    series = []

    for label, series_data, color in series_values:
        points = []
        segments = []
        segment = []
        for index, value in enumerate(series_data):
            if value is None:
                if segment:
                    segments.append(segment)
                    segment = []
                continue
            x = first_x + (last_x - first_x) * index / max(len(dates) - 1, 1)
            y = chart_bottom - chart_height * value / maximum
            value_label = f"{value:.1f}" if isinstance(value, float) and not value.is_integer() else str(int(value))
            point = {
                "x": f"{x:.1f}",
                "y": f"{y:.1f}",
                "date": dates[index]["label"],
                "value": value_label,
            }
            points.append(point)
            segment.append(f"{point['x']},{point['y']}")
        if segment:
            segments.append(segment)
        series.append({"label": label, "color": color, "points": points, "segments": segments})

    tick_indices = sorted({round(index * (len(dates) - 1) / 4) for index in range(5)})
    x_ticks = []
    for index in tick_indices:
        x = first_x + (last_x - first_x) * index / max(len(dates) - 1, 1)
        x_ticks.append({"x": f"{x:.1f}", "label": dates[index]["label"]})

    grid_lines = []
    for value in sorted({maximum, maximum / 2, 0}, reverse=True):
        y = chart_bottom - chart_height * value / maximum
        label = f"{value:.1f}" if isinstance(value, float) and not value.is_integer() else str(int(value))
        grid_lines.append({"y": f"{y:.1f}", "label": label})

    return {"series": series, "x_ticks": x_ticks, "grid_lines": grid_lines}


def _format_duration(minutes):
    if minutes is None:
        return "No completed replies"
    total_minutes = round(minutes)
    hours, remaining_minutes = divmod(total_minutes, 60)
    if hours:
        return f"{hours}h {remaining_minutes}m"
    return f"{remaining_minutes}m"


def _response_times(start_at, end_at):
    thread_ids = Message.objects.filter(
        thread__queue=MessageThread.Queue.FRONT_OFFICE,
        from_patient=True,
        created_at__gte=start_at,
        created_at__lt=end_at,
    ).values_list("thread_id", flat=True).distinct()
    rows = Message.objects.filter(thread_id__in=thread_ids).order_by("thread_id", "created_at").values_list(
        "thread_id", "from_patient", "created_at"
    )

    durations_by_day = defaultdict(list)
    durations = []
    awaiting_count = 0
    for _, thread_messages in groupby(rows, key=lambda row: row[0]):
        waiting_since = None
        for _, from_patient, created_at in thread_messages:
            if from_patient:
                if waiting_since is None:
                    waiting_since = created_at
            elif waiting_since is not None:
                if start_at <= waiting_since < end_at:
                    minutes = (created_at - waiting_since).total_seconds() / 60
                    if minutes >= 0:
                        durations.append(minutes)
                        durations_by_day[timezone.localdate(waiting_since)].append(minutes)
                waiting_since = None
        if waiting_since is not None and start_at <= waiting_since < end_at:
            awaiting_count += 1

    return durations_by_day, durations, awaiting_count


def build_performance_context(*, office, days):
    today = timezone.localdate()
    first_day = today - timedelta(days=days - 1)
    last_day = today + timedelta(days=1)
    current_tz = timezone.get_current_timezone()
    start_at = timezone.make_aware(datetime.combine(first_day, time.min), current_tz)
    end_at = timezone.make_aware(datetime.combine(last_day, time.min), current_tz)
    date_values = [first_day + timedelta(days=index) for index in range(days)]
    chart_dates = [{"date": day, "label": f"{day:%b} {day.day}"} for day in date_values]

    message_counts = {day: 0 for day in date_values}
    for row in (
        Message.objects.filter(
            thread__queue=MessageThread.Queue.FRONT_OFFICE,
            created_at__gte=start_at,
            created_at__lt=end_at,
        )
        .annotate(day=TruncDate("created_at"))
        .values("day")
        .annotate(total=Count("id"))
    ):
        if row["day"] in message_counts:
            message_counts[row["day"]] = row["total"]

    appointment_query = Appointment.objects.filter(start__gte=start_at, start__lt=end_at).exclude(
        status=Appointment.Status.CANCELLED
    )
    if office is not None:
        appointment_query = appointment_query.filter(office=office)
    appointment_counts = {day: 0 for day in date_values}
    for row in (
        appointment_query.annotate(day=TruncDate("start"))
        .values("day")
        .annotate(total=Count("id"))
    ):
        if row["day"] in appointment_counts:
            appointment_counts[row["day"]] = row["total"]

    thread_query = MessageThread.objects.filter(
        queue=MessageThread.Queue.FRONT_OFFICE,
        created_at__gte=start_at,
        created_at__lt=end_at,
    ).order_by("created_at")
    subject_topics = {}
    for subject, created_at in thread_query.values_list("subject", "created_at"):
        label = " ".join((subject or "").split()) or "No subject"
        key = label.casefold()
        topic = subject_topics.setdefault(key, {"label": label, "counts": {day: 0 for day in date_values}})
        created_day = timezone.localdate(created_at)
        if created_day in topic["counts"]:
            topic["counts"][created_day] += 1
    popular_topics = sorted(
        subject_topics.values(), key=lambda topic: (-sum(topic["counts"].values()), topic["label"].casefold())
    )[:5]
    topic_series = [
        (
            topic["label"],
            [topic["counts"][day] for day in date_values],
            CHART_COLORS[index % len(CHART_COLORS)],
        )
        for index, topic in enumerate(popular_topics)
    ]

    response_by_day, response_durations, awaiting_count = _response_times(start_at, end_at)
    response_medians = [
        median(response_by_day[day]) if response_by_day.get(day) else None for day in date_values
    ]

    providers = Provider.objects.filter(is_active=True)
    if office is not None:
        providers = providers.filter(offices=office)
    provider_ids = list(providers.values_list("id", flat=True))
    provider_appointments = appointment_query.values("provider_id").annotate(total=Count("id"))
    appointment_by_provider = {row["provider_id"]: row["total"] for row in provider_appointments}
    provider_requests = AppointmentRequest.objects.filter(
        preferred_provider_id__in=provider_ids,
        created_at__gte=start_at,
        created_at__lt=end_at,
    ).values("preferred_provider_id").annotate(total=Count("id"))
    requests_by_provider = {row["preferred_provider_id"]: row["total"] for row in provider_requests}
    provider_rows = [
        {
            "name": provider.display_name,
            "requests": requests_by_provider.get(provider.pk, 0),
            "appointments": appointment_by_provider.get(provider.pk, 0),
        }
        for provider in providers
        if requests_by_provider.get(provider.pk, 0) or appointment_by_provider.get(provider.pk, 0)
    ]
    provider_rows.sort(key=lambda row: (-row["requests"], -row["appointments"], row["name"]))
    provider_rows = provider_rows[:8]
    max_provider_volume = max(
        (max(row["requests"], row["appointments"]) for row in provider_rows),
        default=0,
    ) or 1
    for row in provider_rows:
        row["request_width"] = round(row["requests"] * 100 / max_provider_volume)
        row["appointment_width"] = round(row["appointments"] * 100 / max_provider_volume)

    appointment_request_query = AppointmentRequest.objects.filter(created_at__gte=start_at, created_at__lt=end_at)
    if office is not None:
        appointment_request_query = appointment_request_query.filter(
            Q(preferred_office=office) | Q(preferred_provider__offices=office) | Q(appointment__office=office)
        ).distinct()
    response_median = median(response_durations) if response_durations else None
    message_total = sum(message_counts.values())
    appointment_total = sum(appointment_counts.values())
    response_series = [("Median response time (minutes)", response_medians, CHART_COLORS[2])]

    return {
        "days": days,
        "office": office,
        "metrics": {
            "messages": message_total,
            "appointments": appointment_total,
            "requests": appointment_request_query.count(),
            "median_response": _format_duration(response_median),
            "response_sample_count": len(response_durations),
            "awaiting_response": awaiting_count,
        },
        "message_chart": _chart_data(
            chart_dates,
            [("Messages", [message_counts[day] for day in date_values], CHART_COLORS[0])],
        ),
        "appointment_chart": _chart_data(
            chart_dates,
            [("Appointments", [appointment_counts[day] for day in date_values], CHART_COLORS[1])],
        ),
        "response_chart": _chart_data(chart_dates, response_series),
        "topic_chart": _chart_data(chart_dates, topic_series),
        "topic_labels": [topic["label"] for topic in popular_topics],
        "provider_rows": provider_rows,
        "chart_dates": chart_dates,
    }