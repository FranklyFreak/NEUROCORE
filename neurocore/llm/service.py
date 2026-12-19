"""Passive orchestration: build a read-only snapshot, call provider, return text."""
from __future__ import annotations

from uuid import uuid4

from neurocore.llm.contracts import LLMRequest, LLMResponse, LLMProvider


class LLMService:
    """Does not persist model output or expose tool/function execution."""

    def __init__(
        self, provider: LLMProvider, context_builder, *,
        system_prompt: str, max_prompt_chars: int = 20000,
    ) -> None:
        if not system_prompt.strip():
            raise ValueError("system_prompt is required")
        if not isinstance(max_prompt_chars, int) or not 1 <= max_prompt_chars <= 100000:
            raise ValueError("max_prompt_chars must be between 1 and 100000")
        self.provider = provider
        self.context_builder = context_builder
        self.system_prompt = system_prompt.strip()
        self.max_prompt_chars = max_prompt_chars

    def generate(self, user_prompt: str, request_id: str | None = None) -> LLMResponse:
        prompt = user_prompt.strip()
        if not prompt:
            raise ValueError("user_prompt cannot be empty")
        if len(prompt) > self.max_prompt_chars:
            raise ValueError("user_prompt exceeds configured size limit")
        snapshot = self.context_builder.build(prompt)
        request = LLMRequest(
            user_prompt=prompt,
            system_prompt=self.system_prompt,
            context_snapshot=snapshot.to_dict(),
            request_id=request_id or str(uuid4()),
        )
        return self.provider.generate(request)

    def cancel(self, request_id: str) -> None:
        """Request provider-side cancellation; no cognitive state is modified."""
        self.provider.cancel(request_id)
