"""
In-process latency metrics for the RAG pipeline.

Every completed /ask request records its per-stage timings (retrieval,
chunking, prompt building, LLM, total). GET /metrics reports the count,
median, 95th percentile and maximum per stage over the most recent requests,
overall and per context scope (document / github / hybrid / general).

The window is in memory: it resets when the process restarts (e.g. when the
free Render instance sleeps). It is meant for spotting where time goes, not
as durable monitoring.
"""

from __future__ import annotations

import math
import threading
import time
from collections import Counter, deque
from typing import Any, Deque, Dict, Iterable, List, Optional

WINDOW = 500

STAGES = (
    "github_or_context_ms",
    "chunking_ms",
    "retrieval_ms",
    "context_formatting_ms",
    "prompt_build_ms",
    "llm_wall_ms",
    "total_ms",
)

_lock = threading.Lock()
_started_at = time.time()
_records: Deque[Dict[str, Any]] = deque(maxlen=WINDOW)
_scopes: Counter = Counter()


def record_request(scope: str, timings: Dict[str, Any]) -> None:
    """Store the stage timings (milliseconds) of one completed request."""
    entry = {"scope": str(scope or "unknown"), "at": time.time()}
    for stage in STAGES:
        value = timings.get(stage)
        if isinstance(value, (int, float)) and value >= 0:
            entry[stage] = float(value)
    with _lock:
        _records.append(entry)
        _scopes[entry["scope"]] += 1


def _percentile(values: List[float], q: float) -> Optional[float]:
    """Nearest-rank percentile (q in [0, 100])."""
    if not values:
        return None
    ordered = sorted(values)
    rank = math.ceil(q / 100 * len(ordered))  # nearest-rank method, 1-based
    index = max(0, min(len(ordered) - 1, rank - 1))
    return round(ordered[index], 1)


def _summarise(records: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    records = list(records)
    stages = {}
    for stage in STAGES:
        values = [r[stage] for r in records if stage in r]
        if values:
            stages[stage] = {
                "count": len(values),
                "p50_ms": _percentile(values, 50),
                "p95_ms": _percentile(values, 95),
                "max_ms": round(max(values), 1),
            }
    return {"requests": len(records), "stages": stages}


def snapshot() -> Dict[str, Any]:
    """Latency summary over the most recent requests (see module docstring)."""
    with _lock:
        records = list(_records)
        scopes_total = dict(_scopes)
    by_scope = {
        scope: _summarise(r for r in records if r["scope"] == scope)
        for scope in sorted({r["scope"] for r in records})
    }
    return {
        "window": WINDOW,
        "uptime_seconds": round(time.time() - _started_at),
        "requests_since_start": scopes_total,
        "overall": _summarise(records),
        "by_scope": by_scope,
        "note": "In-memory; resets when the process restarts.",
    }


def reset() -> None:
    """Clear all recorded requests (used by tests)."""
    with _lock:
        _records.clear()
        _scopes.clear()
