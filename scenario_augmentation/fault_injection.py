"""Submit native faults without fixed settling delays when probes support it."""

from __future__ import annotations

import inspect
from typing import Any


def call_native_fault(problem: Any, operation: str) -> Any:
    """Use the probe-based fast path without changing native experiment defaults."""
    if operation not in {"inject", "recover"}:
        raise ValueError(f"Unsupported fault operation: {operation}")
    method = getattr(problem, f"{operation}_fault")
    if operation == "inject":
        try:
            parameters = inspect.signature(method).parameters
        except (TypeError, ValueError):
            parameters = {}
        if "settle_seconds" in parameters:
            return method(settle_seconds=0)
    return method()
