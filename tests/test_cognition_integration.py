"""Cross-block B0-B4 integration using a real temporary Runtime and SQLite."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from uuid import uuid4

from neurocore.core.runtime import NeuroCore


class CognitionIntegrationTests(unittest.TestCase):
    def test_memory_goals_attention_eviction_usage_and_restart_work_together(self):
        with TemporaryDirectory() as temp:
            data_dir = Path(temp)
            runtime = NeuroCore(data_dir)

            source_memory = runtime.memory.create(
                "episodic", "Реальное событие для сквозной проверки", "test:integration",
            )
            target_memory = runtime.memory.create(
                "semantic", "Подтверждённое понятие для сквозной проверки", "test:integration",
            )
            link = runtime.memory.associate(
                source_memory.memory_id, target_memory.memory_id,
                "related_to", "Связь создана в интеграционном сценарии",
                "test:integration", strength=0.55,
            )
            used_link = runtime.memory.confirm_association_use(
                link.link_id, "user:integration",
                "Пользователь подтвердил фактическое использование",
                str(uuid4()),
            )
            reclassified = runtime.memory.reclassify_association(
                link_id=link.link_id,
                relation_kind="supports",
                expected_relation_kind="related_to",
                rationale="Уточнение после явного подтверждения",
                source="user:integration",
                operation_id=str(uuid4()),
                direction_confirmed=True,
            )
            self.assertEqual(reclassified.link_id, link.link_id)
            self.assertEqual(reclassified.relation_type, "related_to")
            self.assertEqual(reclassified.relation_kind, "supports")
            self.assertEqual(reclassified.strength, 0.55)
            self.assertEqual(reclassified.confirmed_use_count, 1)
            self.assertEqual(len(runtime.memory.association_usage(link.link_id)), 1)

            goal = runtime.goals.create_goal(
                "Сквозная цель", "test:integration",
                desired_outcome="Согласованное состояние когнитивных служб",
            )
            runtime.goals.activate(
                goal.goal_id, "test:integration", "Начинаем проверку", str(uuid4()),
            )
            task = runtime.tasks.create_task("Сквозная задача", "test:integration")
            runtime.tasks.assign_goal(task.task_id, goal.goal_id, "test:integration")
            runtime.tasks.activate(task.task_id)

            context = runtime.working_memory.create_context(
                "Сквозной рабочий контекст", "test:integration", capacity=2,
            )
            runtime.tasks.attach_context(task.task_id, context.context_id)
            low = runtime.working_memory.add_text(
                context.context_id, "Элемент с низким приоритетом", "test:integration",
                priority=0.4,
            )
            high = runtime.working_memory.add_text(
                context.context_id, "Элемент с высоким приоритетом", "test:integration",
                priority=0.8,
            )
            runtime.working_memory.select_current_context(context.context_id, "user:integration")
            evaluation = runtime.attention.evaluate()
            self.assertTrue(evaluation.active_work_relevance)
            self.assertEqual(evaluation.selected_item_id, high.item_id)
            self.assertEqual(runtime.working_memory.get_item(high.item_id).focus_source, "automatic")

            runtime.working_memory.focus(low.item_id)
            incoming = runtime.working_memory.add_text(
                context.context_id, "Более важный входящий элемент", "test:integration",
                priority=0.9, operation_id="b5-stable-add-operation",
            )
            self.assertEqual(incoming.capacity_decision, "capacity_eviction")
            self.assertEqual(incoming.evicted_item_id, high.item_id)
            self.assertEqual(runtime.working_memory.get_item(high.item_id).status, "evicted")
            self.assertEqual(runtime.working_memory.get_item(low.item_id).focus_source, "manual")

            replay = runtime.working_memory.add_text(
                context.context_id, "Более важный входящий элемент", "test:integration",
                priority=0.9, operation_id="b5-stable-add-operation",
            )
            self.assertEqual(replay.item_id, incoming.item_id)
            self.assertEqual(replay.status, "active")
            self.assertEqual(
                len([
                    row for row in runtime.working_memory.add_operations(context.context_id)
                    if row["operation_id"] == "b5-stable-add-operation"
                ]),
                1,
            )

            runtime.working_memory.clear_focus(context.context_id, "user:integration")
            self.assertEqual(runtime.working_memory.get_item(incoming.item_id).focus_source, "automatic")
            self.assertFalse(runtime.working_memory.get_item(low.item_id).focused)

            runtime.close()
            runtime = NeuroCore(data_dir)

            restored_link = next(
                item for item in runtime.memory.links() if item.link_id == link.link_id
            )
            self.assertEqual(restored_link.relation_kind, "supports")
            self.assertEqual(restored_link.relation_type, "related_to")
            self.assertEqual(restored_link.confirmed_use_count, 1)
            self.assertEqual(restored_link.strength, 0.55)
            self.assertEqual(len(runtime.memory.association_usage(link.link_id)), 1)

            self.assertEqual(runtime.goals.get_goal(goal.goal_id).status, "active")
            restored_task = runtime.tasks.get_task(task.task_id)
            self.assertEqual(restored_task.status, "active")
            self.assertEqual(restored_task.goal_id, goal.goal_id)
            current = runtime.working_memory.get_current_context()
            self.assertEqual(current.context_id, context.context_id)
            self.assertEqual(current.task_id, task.task_id)
            self.assertEqual(runtime.working_memory.get_item(high.item_id).status, "evicted")
            self.assertEqual(runtime.working_memory.get_item(high.item_id).content, "Элемент с высоким приоритетом")
            self.assertEqual(runtime.working_memory.get_item(low.item_id).focus_source, None)
            self.assertEqual(runtime.working_memory.get_item(incoming.item_id).focus_source, "automatic")
            self.assertTrue(runtime.attention.decisions(context.context_id))
            self.assertTrue(runtime.working_memory.add_operations(context.context_id))

            self.assertEqual(runtime.store._connection.execute("PRAGMA integrity_check").fetchone()[0], "ok")
            self.assertEqual(runtime.store._connection.execute("PRAGMA foreign_key_check").fetchall(), [])
            event_types = {
                row["event_type"] for row in runtime.store.recent_events(500)
            }
            self.assertIn("memory.association_usage_confirmed", event_types)
            self.assertIn("working_memory.item_added", event_types)
            runtime.close()


if __name__ == "__main__":
    unittest.main()
