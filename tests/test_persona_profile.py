"""Persona profile loading and prompt integration tests."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from neurocore.core.runtime import NeuroCore
from neurocore.cognition.persona import PersonaProfileError


class PersonaProfileTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.runtime = NeuroCore(Path(self.temp.name))

    def tearDown(self):
        self.runtime.close()
        self.temp.cleanup()

    def test_default_profile_is_created_and_applied_only_to_dialogue_and_cognition(self):
        path = Path(self.temp.name) / "personality.txt"
        self.assertTrue(path.is_file())
        self.assertIn("любопытство", self.runtime.persona.profile_text.lower())
        self.assertIn("ПРОФИЛЬ ЛИЧНОСТИ", self.runtime.conversation_llm.system_prompt)
        self.assertIn("ПРОФИЛЬ ЛИЧНОСТИ", self.runtime.llm.system_prompt)
        self.assertNotIn("ПРОФИЛЬ ЛИЧНОСТИ", self.runtime.agent_llm.system_prompt)

    def test_profile_update_is_atomic_and_refreshes_bound_prompts(self):
        new_profile = "Хроника говорит лаконично, сохраняет лёгкую иронию и проверяет факты."
        self.runtime.persona.update(new_profile, actor="user:test")
        self.assertEqual(self.runtime.persona.profile_text, new_profile)
        self.assertEqual(
            (Path(self.temp.name) / "personality.txt").read_text(encoding="utf-8").strip(),
            new_profile,
        )
        self.assertIn(new_profile, self.runtime.conversation_llm.system_prompt)
        self.assertIn(new_profile, self.runtime.llm.system_prompt)

    def test_invalid_profile_is_rejected_without_replacing_current_profile(self):
        before = self.runtime.persona.profile_text
        with self.assertRaises(PersonaProfileError):
            self.runtime.persona.update("   ")
        with self.assertRaises(PersonaProfileError):
            self.runtime.persona.update("x" * (self.runtime.persona.MAX_PROFILE_CHARS + 1))
        self.assertEqual(self.runtime.persona.profile_text, before)
        self.assertEqual(
            (Path(self.temp.name) / "personality.txt").read_text(encoding="utf-8").strip(),
            before,
        )

    def test_external_profile_edit_can_be_reloaded(self):
        path = Path(self.temp.name) / "personality.txt"
        path.write_text("Новый профиль после внешнего редактирования.", encoding="utf-8")
        self.runtime.persona.reload()
        self.assertIn("Новый профиль после внешнего редактирования.", self.runtime.conversation_llm.system_prompt)


if __name__ == "__main__":
    unittest.main()
