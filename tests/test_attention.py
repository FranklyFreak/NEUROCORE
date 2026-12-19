"""Attention service tests use real SQLite state and runtime services."""
from pathlib import Path
from tempfile import TemporaryDirectory
import sqlite3
import unittest
from uuid import uuid4

from neurocore.core.runtime import NeuroCore


class AttentionServiceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = TemporaryDirectory()
        self.data_dir = Path(self.temp_dir.name)
        self.runtime = NeuroCore(self.data_dir)
        self.context = self.runtime.working_memory.create_context(
            "Контекст внимания", "test:attention", capacity=8,
        )

    def tearDown(self) -> None:
        self.runtime.close()
        self.temp_dir.cleanup()

    def test_no_context_is_not_implicitly_selected(self):
        item = self.runtime.working_memory.add_text(
            self.context.context_id, "Реальный элемент", "test:user",
        )
        self.assertIsNone(self.runtime.working_memory.get_current_context())
        self.assertIsNone(self.runtime.attention.recompute())
        self.assertFalse(self.runtime.working_memory.get_item(item.item_id).focused)
        self.assertEqual(self.runtime.attention.decisions(), [])

    def test_select_context_recomputes_to_highest_priority_real_item(self):
        low = self.runtime.working_memory.add_text(
            self.context.context_id, "Низкий приоритет", "test:user", priority=0.2,
        )
        high = self.runtime.working_memory.add_text(
            self.context.context_id, "Высокий приоритет", "test:user", priority=0.9,
        )
        selected = self.runtime.working_memory.select_current_context(
            self.context.context_id, "user:desktop",
        )
        self.assertEqual(selected.context_id, self.context.context_id)
        self.assertEqual(self.runtime.working_memory.get_item(high.item_id).focus_source, "automatic")
        self.assertFalse(self.runtime.working_memory.get_item(low.item_id).focused)
        decisions = self.runtime.attention.decisions(self.context.context_id)
        self.assertEqual(len(decisions), 1)
        self.assertEqual(decisions[0]["selected_item_id"], high.item_id)
        self.assertEqual(decisions[0]["reason"], "highest_salience")

    def test_manual_focus_is_never_replaced_and_clear_allows_recompute(self):
        high = self.runtime.working_memory.add_text(
            self.context.context_id, "Высокий", "test:user", priority=1.0,
        )
        low = self.runtime.working_memory.add_text(
            self.context.context_id, "Ручной низкий", "test:user", priority=0.1,
        )
        self.runtime.working_memory.select_current_context(self.context.context_id, "user")
        before = self.runtime.working_memory.get_item(low.item_id).updated_at
        self.runtime.working_memory.focus(low.item_id)
        focused = self.runtime.working_memory.get_item(low.item_id)
        self.assertEqual(focused.focus_source, "manual")
        self.assertEqual(focused.updated_at, before)
        self.runtime.working_memory.set_priority(high.item_id, 1.0)
        self.assertEqual(self.runtime.working_memory.get_item(low.item_id).focus_source, "manual")
        self.runtime.working_memory.clear_focus(self.context.context_id, "user:clear")
        self.assertEqual(self.runtime.working_memory.get_item(high.item_id).focus_source, "automatic")
        self.assertFalse(self.runtime.working_memory.get_item(low.item_id).focused)

    def test_legacy_focus_is_protected_until_explicit_clear(self):
        old = self.runtime.working_memory.add_text(
            self.context.context_id, "Legacy focus", "test:user", priority=0.1,
        )
        better = self.runtime.working_memory.add_text(
            self.context.context_id, "Better candidate", "test:user", priority=1.0,
        )
        self.runtime.store._connection.execute(
            "UPDATE working_items SET focused=1,focus_source='legacy' WHERE item_id=?",
            (old.item_id,),
        )
        self.runtime.store._connection.commit()
        self.runtime.working_memory.select_current_context(self.context.context_id, "user")
        self.assertEqual(self.runtime.working_memory.get_item(old.item_id).focus_source, "legacy")
        decision = self.runtime.attention.decisions(self.context.context_id)[0]
        self.assertEqual(decision["reason"], "legacy_focus_protected")
        self.runtime.working_memory.clear_focus(self.context.context_id, "user:clear-legacy")
        self.assertEqual(self.runtime.working_memory.get_item(better.item_id).focus_source, "automatic")

    def test_only_selected_context_receives_automatic_focus(self):
        first = self.runtime.working_memory.add_text(
            self.context.context_id, "Первый контекст", "test:user", priority=0.5,
        )
        other = self.runtime.working_memory.create_context("Другой", "test:attention")
        second = self.runtime.working_memory.add_text(
            other.context_id, "Второй контекст", "test:user", priority=1.0,
        )
        self.runtime.working_memory.select_current_context(self.context.context_id, "user")
        self.assertEqual(self.runtime.working_memory.get_item(first.item_id).focus_source, "automatic")
        self.assertFalse(self.runtime.working_memory.get_item(second.item_id).focused)
        self.runtime.working_memory.select_current_context(other.context_id, "user")
        self.assertEqual(self.runtime.working_memory.get_item(second.item_id).focus_source, "automatic")
        self.assertEqual(self.runtime.working_memory.get_item(first.item_id).focus_source, "automatic")

    def test_pause_or_close_selected_context_clears_pointer_and_preserves_other_context(self):
        other = self.runtime.working_memory.create_context("Другой", "test:attention")
        other_item = self.runtime.working_memory.add_text(other.context_id, "Сохранённый фокус", "test")
        self.runtime.working_memory.focus(other_item.item_id)
        self.runtime.working_memory.select_current_context(self.context.context_id, "user")
        self.runtime.working_memory.set_context_status(self.context.context_id, "paused")
        self.assertIsNone(self.runtime.working_memory.get_current_context())
        self.assertEqual(self.runtime.working_memory.get_item(other_item.item_id).focus_source, "manual")

    def test_current_context_selection_survives_restart(self):
        self.runtime.working_memory.select_current_context(self.context.context_id, "user")
        self.runtime.close()
        self.runtime = NeuroCore(self.data_dir)
        current = self.runtime.working_memory.get_current_context()
        self.assertIsNotNone(current)
        self.assertEqual(current.context_id, self.context.context_id)

    def test_attention_audit_failure_rolls_back_automatic_focus_change(self):
        first = self.runtime.working_memory.add_text(
            self.context.context_id, "Первый", "test:user", priority=0.4,
        )
        second = self.runtime.working_memory.add_text(
            self.context.context_id, "Второй", "test:user", priority=0.8,
        )
        self.runtime.working_memory.select_current_context(self.context.context_id, "user")
        self.assertEqual(self.runtime.working_memory.get_item(second.item_id).focus_source, "automatic")
        self.runtime.store._connection.execute(
            "UPDATE working_items SET priority=1.0 WHERE item_id=?", (first.item_id,)
        )
        self.runtime.store._connection.commit()
        self.runtime.store._connection.execute(
            """CREATE TRIGGER test_fail_attention_audit BEFORE INSERT ON attention_decisions
               BEGIN SELECT RAISE(ABORT, 'injected attention audit failure'); END"""
        )
        self.runtime.store._connection.commit()
        with self.assertRaisesRegex(sqlite3.IntegrityError, "injected attention audit failure"):
            self.runtime.attention.recompute()
        self.assertEqual(self.runtime.working_memory.get_item(second.item_id).focus_source, "automatic")
        self.assertFalse(self.runtime.working_memory.get_item(first.item_id).focused)

    def test_tie_break_is_stable_and_independent_of_sqlite_row_order(self):
        first = self.runtime.working_memory.add_text(
            self.context.context_id, "Первый ID", "test:user", priority=0.5,
        )
        second = self.runtime.working_memory.add_text(
            self.context.context_id, "Второй ID", "test:user", priority=0.5,
        )
        same_time = "2026-12-19T00:00:00+00:00"
        self.runtime.store._connection.execute(
            "UPDATE working_items SET created_at=?,updated_at=? WHERE item_id IN (?,?)",
            (same_time, same_time, first.item_id, second.item_id),
        )
        self.runtime.store._connection.commit()
        self.runtime.working_memory.select_current_context(self.context.context_id, "user")
        expected = min(first.item_id, second.item_id)
        self.assertEqual(self.runtime.attention.evaluate().selected_item_id, expected)

    def test_task_and_goal_changes_refresh_context_relevance(self):
        task = self.runtime.tasks.create_task("Активная работа", "test:user")
        goal = self.runtime.goals.create_goal("Активная цель", "test:user")
        self.runtime.goals.activate(goal.goal_id, "test:user", "Начинаем", str(uuid4()))
        self.runtime.tasks.assign_goal(task.task_id, goal.goal_id, "test:user")
        self.runtime.tasks.activate(task.task_id)
        self.runtime.tasks.attach_context(task.task_id, self.context.context_id)
        item = self.runtime.working_memory.add_text(
            self.context.context_id, "Элемент активной работы", "test:user",
        )
        self.runtime.working_memory.select_current_context(self.context.context_id, "user")
        self.assertTrue(self.runtime.attention.evaluate().active_work_relevance)
        before = len(self.runtime.attention.decisions(self.context.context_id))
        self.runtime.tasks.interrupt(task.task_id, "Работа приостановлена", "test:user")
        self.runtime.goals.complete(
            goal.goal_id, "test:user", "Цель достигнута", str(uuid4())
        )
        after = self.runtime.attention.decisions(self.context.context_id)
        self.assertGreater(len(after), before)
        self.assertFalse(self.runtime.attention.evaluate().active_work_relevance)
        self.assertEqual(self.runtime.working_memory.get_item(item.item_id).focus_source, "automatic")

    def test_inactive_context_cannot_be_selected(self):
        self.runtime.working_memory.set_context_status(self.context.context_id, "paused")
        with self.assertRaisesRegex(ValueError, "только активный контекст"):
            self.runtime.working_memory.select_current_context(self.context.context_id, "user")
        self.assertIsNone(self.runtime.working_memory.get_current_context())

    def test_priority_change_recomputes_focus_and_records_real_candidates(self):
        first = self.runtime.working_memory.add_text(
            self.context.context_id, "Первый", "test:user", priority=0.2,
        )
        second = self.runtime.working_memory.add_text(
            self.context.context_id, "Второй", "test:user", priority=0.4,
        )
        self.runtime.working_memory.select_current_context(self.context.context_id, "user")
        self.runtime.working_memory.set_priority(first.item_id, 0.9)
        self.assertEqual(self.runtime.working_memory.get_item(first.item_id).focus_source, "automatic")
        decision = self.runtime.attention.decisions(self.context.context_id)[0]
        self.assertEqual(decision["selected_item_id"], first.item_id)
        self.assertEqual({row["item_id"] for row in decision["candidates"]}, {first.item_id, second.item_id})


if __name__ == "__main__":
    unittest.main()
