import logging
import time

from django.db import DatabaseError, transaction

from .models import AIUsageEvent

logger = logging.getLogger("alderwick.ai.usage")


def record_usage(request, surface, outcome, started):
    """Capture operational metadata without interrupting the feature if storage fails."""
    request_id = getattr(request, "request_id", "")
    try:
        with transaction.atomic():
            AIUsageEvent.objects.create(
                surface=surface,
                outcome=outcome,
                duration_ms=round((time.monotonic() - started) * 1000),
                request_id=request_id,
            )
    except DatabaseError as exc:
        logger.warning(
            "ai_usage_write_failed surface=%s request_id=%s error=%s",
            surface, request_id, type(exc).__name__,
        )
