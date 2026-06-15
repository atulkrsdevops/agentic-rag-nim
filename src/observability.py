"""Lightweight observability: per-node timing + structured event logging.

This is deliberately dependency-free (stdlib logging). To graduate to full
tracing for the NCP-AAI observability domain, wrap nodes with OpenTelemetry or
point an LLM tracer (Phoenix / LangSmith) at the graph — the timing hooks below
give you the span boundaries to start from.
"""
from __future__ import annotations

import logging
import time
from contextlib import contextmanager

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-5s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("agentic-rag")


@contextmanager
def span(name: str):
    """Time a node and log its duration. Yields a dict for extra attributes."""
    attrs: dict = {}
    start = time.perf_counter()
    try:
        yield attrs
    finally:
        ms = (time.perf_counter() - start) * 1000
        extra = " ".join(f"{k}={v}" for k, v in attrs.items())
        log.info("node=%s duration_ms=%.0f %s", name, ms, extra)
