"""Timing utilities: percentile stats and structured JSON timing lines.

Both Lambdas emit per-stage timing through `log_timing`, so latency numbers
come from raw structured logs rather than hand measurement.
"""

import json
import sys
import time
from contextlib import contextmanager
from typing import Iterator


def percentile(values: list[float], p: float) -> float:
    """Linear-interpolation percentile, matching numpy.percentile's default."""
    if not values:
        raise ValueError("percentile() requires at least one value")
    data = sorted(values)
    if len(data) == 1:
        return data[0]
    rank = (p / 100) * (len(data) - 1)
    lo, hi = int(rank), min(int(rank) + 1, len(data) - 1)
    frac = rank - lo
    return data[lo] + (data[hi] - data[lo]) * frac


def summarize(values: list[float]) -> dict[str, float]:
    return {
        "n": len(values),
        "min": min(values),
        "p50": percentile(values, 50),
        "p95": percentile(values, 95),
        "p99": percentile(values, 99),
        "max": max(values),
    }


def log_timing(stage: str, ms: float, **extra: object) -> None:
    """Emit one structured JSON timing line to stdout (CloudWatch-friendly)."""
    record = {"stage": stage, "ms": round(ms, 3), **extra}
    print(json.dumps(record), file=sys.stdout)


@contextmanager
def timed(stage: str, **extra: object) -> Iterator[dict[str, float]]:
    """Context manager that logs elapsed wall-clock ms for `stage` on exit."""
    start = time.perf_counter()
    result: dict[str, float] = {}
    try:
        yield result
    finally:
        elapsed_ms = (time.perf_counter() - start) * 1000
        result["ms"] = elapsed_ms
        log_timing(stage, elapsed_ms, **extra)
