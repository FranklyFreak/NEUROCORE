"""Bounded JSON parsing utility; parsed values are data, never executable code."""
from __future__ import annotations

import json
from typing import Any


class JSONParseError(ValueError):
    """Raised when JSON input exceeds safety limits or is malformed."""


class JSONParser:
    COMPONENT_ID = "tools.json_parser"

    def __init__(
        self, *, max_bytes: int = 1_000_000,
        max_depth: int = 32, max_items: int = 10_000,
    ) -> None:
        if not 1 <= max_bytes <= 10_000_000:
            raise ValueError("max_bytes must be between 1 and 10,000,000")
        if not 1 <= max_depth <= 128:
            raise ValueError("max_depth must be between 1 and 128")
        if not 1 <= max_items <= 100_000:
            raise ValueError("max_items must be between 1 and 100,000")
        self.max_bytes = max_bytes
        self.max_depth = max_depth
        self.max_items = max_items

    def parse(self, text: str) -> Any:
        if not isinstance(text, str):
            raise JSONParseError("JSON input must be a string")
        if len(text.encode("utf-8")) > self.max_bytes:
            raise JSONParseError("JSON input exceeds the configured byte limit")
        try:
            value = json.loads(
                text,
                parse_constant=lambda value: (_ for _ in ()).throw(
                    JSONParseError(f"Non-standard JSON constant is not allowed: {value}")
                ),
            )
        except JSONParseError:
            raise
        except (json.JSONDecodeError, UnicodeError, RecursionError) as exc:
            raise JSONParseError(f"Invalid JSON: {exc}") from exc
        self._validate_shape(value)
        return value

    def _validate_shape(self, root: Any) -> None:
        stack = [(root, 1)]
        items = 0
        while stack:
            value, depth = stack.pop()
            if depth > self.max_depth:
                raise JSONParseError("JSON nesting exceeds the configured depth limit")
            if isinstance(value, dict):
                items += len(value)
                stack.extend((item, depth + 1) for item in value.values())
            elif isinstance(value, list):
                items += len(value)
                stack.extend((item, depth + 1) for item in value)
            if items > self.max_items:
                raise JSONParseError("JSON item count exceeds the configured limit")
