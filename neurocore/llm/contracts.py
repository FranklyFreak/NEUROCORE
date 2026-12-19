"""Provider-neutral contracts for passive text generation."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Protocol
from uuid import uuid4


@dataclass(frozen=True)
class LLMRequest:
    user_prompt: str
    system_prompt: str
    context_snapshot: dict[str, Any] = field(default_factory=dict)
    request_id: str = field(default_factory=lambda: str(uuid4()))
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


@dataclass(frozen=True)
class LLMResponse:
    request_id: str
    text: str
    provider: str
    model: str
    created_at: str
    duration_ms: int
    ttft_ms: int = 0


@dataclass(frozen=True)
class ProviderHealth:
    available: bool
    provider: str
    model: str
    details: str = ""


class LLMProvider(Protocol):
    """A provider can generate text only; it receives no Runtime or persistence handle."""

    def generate(self, request: LLMRequest) -> LLMResponse: ...

    def health(self) -> ProviderHealth: ...

    def cancel(self, request_id: str) -> None: ...
