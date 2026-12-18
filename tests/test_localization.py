"""Checks Russian presentation labels without changing stable internal IDs."""
import unittest

from neurocore.visualization import ru


class RussianLocalizationTests(unittest.TestCase):
    def test_known_areas_are_translated(self):
        self.assertEqual(ru.area("Core Runtime"), "Ядро системы")
        self.assertEqual(ru.area("Persistence"), "Хранение данных")

    def test_component_names_are_translated_but_unknown_values_are_preserved(self):
        self.assertEqual(ru.component_name("Event Bus"), "Шина событий")
        self.assertEqual(ru.component_name("Future Component"), "Future Component")

    def test_event_log_translation_preserves_unknown_messages(self):
        self.assertEqual(ru.event_type("runtime.started"), "система запущена")
        self.assertEqual(
            ru.event_message("runtime.started", "NEUROCORE runtime started"),
            "Среда выполнения NEUROCORE запущена.",
        )
        self.assertEqual(ru.event_type("future.event"), "future.event")


if __name__ == "__main__":
    unittest.main()
