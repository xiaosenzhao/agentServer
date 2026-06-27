from __future__ import annotations

import time
from datetime import datetime


def calc_next_run_ms(cron_expr: str, after_ms: float = 0) -> float:
    """Calculate the next run time in milliseconds from a cron expression.
    Simplified: supports '* * * * *' (minute hour day month weekday).
    For demo purposes, uses a simple parser. Production should use croniter.
    """
    try:
        from croniter import croniter
        base = datetime.fromtimestamp((after_ms or time.time() * 1000) / 1000)
        it = croniter(cron_expr, base)
        next_dt = it.get_next(datetime)
        return next_dt.timestamp() * 1000
    except ImportError:
        return (time.time() + 60) * 1000
