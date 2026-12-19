"""Passive local LLM adapters; never imported into Runtime by default."""
from neurocore.llm.contracts import LLMRequest, LLMResponse, LLMProvider, ProviderHealth
from neurocore.llm.context import CognitiveContextBuilder, ContextSnapshot
from neurocore.llm.ollama import OllamaConfig, OllamaProvider
from neurocore.llm.service import LLMService

__all__ = [
    "LLMRequest", "LLMResponse", "LLMProvider", "ProviderHealth",
    "CognitiveContextBuilder", "ContextSnapshot", "OllamaConfig",
    "OllamaProvider", "LLMService",
]
