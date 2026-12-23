"""Versioned SSE execution event contract and thread-safe, secret-redacting stream emitter."""

from __future__ import annotations

import contextvars
import datetime
import queue
import threading
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable

from api.observability import get_request_id, sanitize_log_fields

EVENT_SCHEMA_VERSION = "1.0"
DEFAULT_MAX_TIMELINE_EVENTS = 160

_ACTIVE_EMITTER_VAR: contextvars.ContextVar["EventStreamEmitter | None"] = contextvars.ContextVar(
    "rag_event_emitter",
    default=None,
)


def _utc_now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def _sanitize_event_data(raw: dict[str, Any] | None) -> dict[str, Any]:
    """Recursively redact sensitive keys and cap string/list lengths for safe SSE delivery."""
    if not raw:
        return {}
    safe = sanitize_log_fields(raw)
    result: dict[str, Any] = {}
    for key, val in safe.items():
        if isinstance(val, dict):
            result[key] = _sanitize_event_data(val)
        elif isinstance(val, list):
            result[key] = [
                _sanitize_event_data(item)
                if isinstance(item, dict)
                else (item[:200] + "..." if isinstance(item, str) and len(item) > 200 else item)
                for item in val[:25]
            ]
        else:
            result[key] = val
    return result


@dataclass(frozen=True)
class ExecutionEvent:
    """Versioned, monotonically ordered execution event emitted over SSE."""

    event_id: int
    event_type: str
    request_id: str
    thread_id: str
    timestamp: str
    stage: str
    status: str
    data: dict[str, Any] = field(default_factory=dict)
    schema_version: str = EVENT_SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "event_id": self.event_id,
            "event_type": self.event_type,
            "request_id": self.request_id,
            "thread_id": self.thread_id,
            "timestamp": self.timestamp,
            "stage": self.stage,
            "status": self.status,
            "data": self.data,
        }


class EventStreamEmitter:
    """Thread-safe bounded event emitter supporting live SSE queues and persisted timelines."""

    def __init__(
        self,
        *,
        thread_id: str = "",
        request_id: str | None = None,
        sink: Callable[[ExecutionEvent], None] | None = None,
        max_events: int = DEFAULT_MAX_TIMELINE_EVENTS,
        cancel_event: threading.Event | None = None,
    ) -> None:
        self.thread_id = str(thread_id or "")
        rid = request_id or get_request_id()
        self.request_id = rid if rid and rid != "-" else uuid.uuid4().hex
        self._sink = sink
        self._max_events = max(20, int(max_events))
        self._cancel_event = cancel_event or threading.Event()
        self._lock = threading.Lock()
        self._next_id = 1
        self._timeline: list[dict[str, Any]] = []
        self._closed = False

    def is_cancelled(self) -> bool:
        return self._cancel_event.is_set()

    def cancel(self) -> None:
        self._cancel_event.set()

    def set_thread_id(self, thread_id: str) -> None:
        with self._lock:
            self.thread_id = str(thread_id or "")

    def emit(
        self,
        event_type: str,
        *,
        stage: str,
        status: str,
        data: dict[str, Any] | None = None,
        persist: bool = True,
        sanitize: bool = True,
    ) -> ExecutionEvent | None:
        """Publish an execution event with monotonically increasing event_id (sanitized by default)."""
        event_data = _sanitize_event_data(data) if sanitize else dict(data or {})
        with self._lock:
            if self._closed:
                return None
            ev = ExecutionEvent(
                event_id=self._next_id,
                event_type=event_type,
                request_id=self.request_id,
                thread_id=self.thread_id,
                timestamp=_utc_now_iso(),
                stage=stage,
                status=status,
                data=event_data,
            )
            self._next_id += 1
            if persist and len(self._timeline) < self._max_events:
                self._timeline.append(ev.to_dict())

        if self._sink is not None:
            try:
                self._sink(ev)
            except Exception:
                # Never let a disconnected/failing stream sink crash backend work.
                pass
        return ev

    def emit_token(self, event_type: str, *, stage: str, text: str) -> ExecutionEvent | None:
        """Emit an unpersisted streaming token/chunk event (avoids bloating persisted DB timelines)."""
        if not text:
            return None
        return self.emit(
            event_type,
            stage=stage,
            status="streaming",
            data={"delta": text},
            persist=False,
            sanitize=False,
        )

    def snapshot_timeline(self) -> list[dict[str, Any]]:
        """Return a safe copy of persisted observable execution events (no raw token spam)."""
        with self._lock:
            return list(self._timeline)

    def close(self) -> None:
        with self._lock:
            self._closed = True


def get_active_emitter() -> EventStreamEmitter | None:
    return _ACTIVE_EMITTER_VAR.get()


def set_active_emitter(emitter: EventStreamEmitter | None) -> contextvars.Token["EventStreamEmitter | None"]:
    return _ACTIVE_EMITTER_VAR.set(emitter)


def reset_active_emitter(token: contextvars.Token["EventStreamEmitter | None"]) -> None:
    _ACTIVE_EMITTER_VAR.reset(token)


def emit_active_event(
    event_type: str,
    *,
    stage: str,
    status: str,
    data: dict[str, Any] | None = None,
    persist: bool = True,
) -> ExecutionEvent | None:
    emitter = get_active_emitter()
    if emitter is None:
        return None
    return emitter.emit(event_type, stage=stage, status=status, data=data, persist=persist)


def format_sse_frame(event: ExecutionEvent) -> str:
    """Format an ExecutionEvent as a standard Server-Sent Events (SSE) message frame."""
    import json

    payload = json.dumps(event.to_dict(), default=str, ensure_ascii=False)
    return f"id: {event.event_id}\nevent: {event.event_type}\ndata: {payload}\n\n"

