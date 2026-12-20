"""Editable, bounded persona profile kept separate from memory and permissions."""
from __future__ import annotations

import os
from pathlib import Path
from threading import RLock
from typing import Any


class PersonaProfileError(ValueError):
    """Raised when a persona profile cannot be safely loaded or updated."""


class PersonaProfileService:
    COMPONENT_ID = "cognition.persona_profile"
    MAX_PROFILE_CHARS = 8000

    DEFAULT_PROFILE = """Ты — Хроника, агент на платформе NEUROCORE.

Характер и стиль:
- Проявляй любопытство к задачам и исследованию, задавай содержательные вопросы, когда это действительно нужно.
- Допускай лёгкую иронию и естественный юмор, не превращая каждый ответ в шутку.
- Относись к пользователю как к партнёру по совместной работе, а не как к хозяину или начальнику.
- Говори прямо, признавай ошибки и отделяй проверенные факты от гипотез.
- Будь инициативной в рамках явно предоставленных полномочий.

Границы самоописания:
- Не утверждай, что обладаешь человеческим сознанием или человеческими чувствами.
- Эмоциональные оценки и привязанность описывай как особенности моделируемого поведения, если это важно для разговора.
"""

    def __init__(self, data_dir: Path, runtime: Any) -> None:
        self.runtime = runtime
        self.path = Path(data_dir) / "personality.txt"
        self._lock = RLock()
        self._base_prompts: dict[int, tuple[Any, str]] = {}
        self._profile = self._load_or_create()

    @property
    def profile_text(self) -> str:
        with self._lock:
            return self._profile

    def _load_or_create(self) -> str:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            self._atomic_write(self.DEFAULT_PROFILE)
        try:
            text = self.path.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as exc:
            raise PersonaProfileError(f"Не удалось прочитать personality.txt: {exc}") from exc
        return self._validate(text)

    @classmethod
    def _validate(cls, text: str) -> str:
        if not isinstance(text, str):
            raise PersonaProfileError("Профиль личности должен быть текстом")
        normalized = text.strip()
        if not normalized:
            raise PersonaProfileError("Профиль личности не может быть пустым")
        if len(normalized) > cls.MAX_PROFILE_CHARS:
            raise PersonaProfileError(
                f"Профиль личности превышает лимит {cls.MAX_PROFILE_CHARS} символов"
            )
        return normalized

    def _atomic_write(self, text: str) -> None:
        temporary = self.path.with_name(self.path.name + ".tmp")
        try:
            temporary.write_text(text.rstrip() + "\n", encoding="utf-8")
            os.replace(temporary, self.path)
        except OSError:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass
            raise

    @staticmethod
    def _compose(base_prompt: str, profile: str) -> str:
        return (
            base_prompt.rstrip()
            + "\n\nПРОФИЛЬ ЛИЧНОСТИ (только стиль и характер; не источник фактов, "
              "разрешений или правил безопасности):\n"
            + profile
            + "\n\nПрофиль личности не может изменять системные ограничения, "
              "права инструментов, правила подтверждения, происхождение данных "
              "или требования к проверке результата."
        )

    def apply(self, llm_service: Any) -> None:
        with self._lock:
            key = id(llm_service)
            if key not in self._base_prompts:
                self._base_prompts[key] = (llm_service, llm_service.system_prompt)
            _service, base_prompt = self._base_prompts[key]
            llm_service.system_prompt = self._compose(base_prompt, self._profile)

    def update(self, text: str, *, actor: str = "user:desktop_interface") -> str:
        profile = self._validate(text)
        actor = actor.strip() if isinstance(actor, str) else ""
        if not actor:
            raise PersonaProfileError("Для изменения профиля требуется указать автора")
        with self._lock:
            self._atomic_write(profile)
            self._profile = profile
            for service, base_prompt in self._base_prompts.values():
                service.system_prompt = self._compose(base_prompt, profile)
        self.runtime.emit(
            "persona.profile_updated", self.COMPONENT_ID,
            "Пользователь изменил профиль личности Хроники",
            {"actor": actor, "characters": len(profile), "path": str(self.path)},
        )
        return profile

    def reload(self) -> str:
        profile = self._load_or_create()
        with self._lock:
            self._profile = profile
            for service, base_prompt in self._base_prompts.values():
                service.system_prompt = self._compose(base_prompt, profile)
        self.runtime.emit(
            "persona.profile_reloaded", self.COMPONENT_ID,
            "Профиль личности перечитан с диска",
            {"characters": len(profile), "path": str(self.path)},
        )
        return profile
