"""Passive orchestration: build a read-only snapshot, call provider, return text."""
from __future__ import annotations

from uuid import uuid4
from threading import Event
import time

from neurocore.llm.contracts import LLMRequest, LLMResponse, LLMProvider
from neurocore.core.tracing import component_call


class LLMServiceCancelled(RuntimeError):
    """A request was cancelled before provider dispatch."""


class LLMService:
    """Does not persist model output or expose tool/function execution."""

    def __init__(
        self, provider: LLMProvider, context_builder, *,
        system_prompt: str, max_prompt_chars: int = 20000,
        component_id: str = "llm.llm_service",
    ) -> None:
        if not system_prompt.strip():
            raise ValueError("system_prompt is required")
        if not isinstance(max_prompt_chars, int) or not 1 <= max_prompt_chars <= 100000:
            raise ValueError("max_prompt_chars must be between 1 and 100000")
        self.provider = provider
        self.context_builder = context_builder
        self.system_prompt = system_prompt.strip()
        self.max_prompt_chars = max_prompt_chars
        self.component_id = component_id

    def generate(
        self, user_prompt: str, request_id: str | None = None,
        cancel_event: Event | None = None,
        on_delta=None,
    ) -> LLMResponse:
        prompt = user_prompt.strip()
        if not prompt:
            raise ValueError("user_prompt cannot be empty")
        if len(prompt) > self.max_prompt_chars:
            raise ValueError("user_prompt exceeds configured size limit")
        request_id = request_id or str(uuid4())
        prepare = getattr(self.provider, "prepare_request", None)
        discard = getattr(self.provider, "discard_request", None)
        prepared = callable(prepare)
        if prepared:
            prepare(request_id)
        try:
            if cancel_event is not None and cancel_event.is_set():
                raise LLMServiceCancelled("LLM request cancelled before context construction")
            runtime = getattr(self.context_builder, "runtime", None)
            if runtime is None:
                snapshot = self.context_builder.build(prompt)
            else:
                with component_call(runtime, self.component_id, "llm.cognitive_context_builder", "build_context"):
                    snapshot = self.context_builder.build(prompt)
            if cancel_event is not None and cancel_event.is_set():
                raise LLMServiceCancelled("LLM request cancelled during context construction")
            request = LLMRequest(
                user_prompt=prompt,
                system_prompt=self.system_prompt,
                context_snapshot=snapshot.to_dict(),
                request_id=request_id,
            )
            if cancel_event is not None and cancel_event.is_set():
                raise LLMServiceCancelled("LLM request cancelled before provider dispatch")
            stream = getattr(self.provider, "generate_stream", None)
            provider_started = time.monotonic()
            first_delta_seen = False

            def forward_delta(fragment: str) -> None:
                nonlocal first_delta_seen
                if on_delta is not None:
                    elapsed_ms = None
                    if not first_delta_seen:
                        first_delta_seen = True
                        elapsed_ms = max(0, int((time.monotonic() - provider_started) * 1000))
                    on_delta(fragment, elapsed_ms)

            if runtime is None:
                if callable(stream):
                    return stream(request, on_delta=forward_delta if on_delta is not None else None)
                response = self.provider.generate(request)
            else:
                with component_call(runtime, self.component_id, "llm.ollama_provider", "generate_stream" if callable(stream) else "generate"):
                    if callable(stream):
                        return stream(request, on_delta=forward_delta if on_delta is not None else None)
                    response = self.provider.generate(request)
            if on_delta is not None and response.text:
                on_delta(response.text, response.ttft_ms or response.duration_ms)
            return response
        finally:
            if prepared and callable(discard):
                discard(request_id)

    def cancel(self, request_id: str) -> None:
        """Request provider-side cancellation; no cognitive state is modified."""
        self.provider.cancel(request_id)
