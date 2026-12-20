"""Runtime call tracing for truthful component-graph activity."""
from __future__ import annotations

from contextlib import contextmanager
from time import monotonic
from uuid import uuid4


@contextmanager
def component_call(runtime, source_id: str, target_id: str, operation: str):
    """Emit paired events around a real in-process component invocation."""
    call_id = str(uuid4())
    started = monotonic()
    runtime.emit(
        "component.call_started", source_id,
        f"{source_id} -> {target_id}: {operation}",
        {"call_id": call_id, "target_component_id": target_id, "operation": operation},
    )
    status = "completed"
    error = None
    try:
        yield call_id
    except Exception as exc:
        status = "failed"
        error = f"{type(exc).__name__}: {str(exc)[:300]}"
        raise
    finally:
        runtime.emit(
            "component.call_finished", source_id,
            f"{source_id} -> {target_id}: {status}",
            {
                "call_id": call_id,
                "target_component_id": target_id,
                "operation": operation,
                "status": status,
                "duration_ms": max(0, int((monotonic() - started) * 1000)),
                "error": error,
            },
        )
