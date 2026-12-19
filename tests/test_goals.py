"""Goal hierarchy, lifecycle audit and explicit task-goal relationship tests."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
import sqlite3
import unittest
from uuid import uuid4

from neurocore.core.runtime import NeuroCore
from neurocore.goals import GoalIdempotencyConflictError, StaleGoalTransitionError


class GoalServiceTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.data_dir = Path(self.temp.name)
        self.runtime = NeuroCore(self.data_dir)

    def tearDown(self):
        self.runtime.close()
        self.temp.cleanup()

    def create_active_goal(self, title="Main goal"):
        goal = self.runtime.goals.create_goal(title, "test:user")
        return self.runtime.goals.activate(
            goal.goal_id, "test:user", "Start work", str(uuid4()), "pending"
        )

    def test_goal_persists_with_provenance_and_metadata(self):
        goal = self.runtime.goals.create_goal(
            "Build cognition", "test:user", "Description", "Expected outcome",
            metadata={"milestone": "B1"},
        )
        self.assertEqual(goal.status, "pending")
        self.assertEqual(goal.source, "test:user")
        self.assertEqual(goal.metadata, {"milestone": "B1"})
        self.runtime.close()
        self.runtime = NeuroCore(self.data_dir)
        restored = self.runtime.goals.get_goal(goal.goal_id)
        self.assertEqual(restored.title, "Build cognition")
        self.assertEqual(restored.metadata["milestone"], "B1")

    def test_goal_requires_title_and_source(self):
        with self.assertRaises(ValueError):
            self.runtime.goals.create_goal(" ", "test:user")
        with self.assertRaises(ValueError):
            self.runtime.goals.create_goal("A goal", " ")

    def test_goal_hierarchy_requires_existing_nonterminal_parent(self):
        parent = self.runtime.goals.create_goal("Parent", "test:user")
        child = self.runtime.goals.create_goal(
            "Child", "test:user", parent_goal_id=parent.goal_id,
        )
        self.assertEqual(child.parent_goal_id, parent.goal_id)
        with self.assertRaises(KeyError):
            self.runtime.goals.create_goal("Orphan", "test:user", parent_goal_id="missing")
        active = self.runtime.goals.activate(
            parent.goal_id, "test:user", "Activate", str(uuid4()), "pending"
        )
        active_child = self.runtime.goals.activate(
            child.goal_id, "test:user", "Activate child", str(uuid4()), "pending"
        )
        self.runtime.goals.complete(
            active_child.goal_id, "test:user", "Complete child", str(uuid4()), "active"
        )
        self.runtime.goals.complete(
            active.goal_id, "test:user", "Complete parent", str(uuid4()), "active"
        )
        with self.assertRaises(ValueError):
            self.runtime.goals.create_goal(
                "Late child", "test:user", parent_goal_id=parent.goal_id,
            )

    def test_sql_rejects_children_of_terminal_parent(self):
        parent = self.runtime.goals.create_goal("Terminal parent", "test:user")
        self.runtime.goals.cancel(
            parent.goal_id, "test:user", "No longer needed", str(uuid4()), "pending"
        )
        with self.assertRaisesRegex(sqlite3.IntegrityError, "terminal goal"):
            self.runtime.store._connection.execute(
                """INSERT INTO goals(
                    goal_id,title,status,parent_goal_id,source,created_at,updated_at,metadata_json
                ) VALUES(?,?,'pending',?,?,datetime('now'),datetime('now'),'{}')""",
                (str(uuid4()), "Forbidden child", parent.goal_id, "test:sql"),
            )
        self.runtime.store._connection.rollback()

    def test_sql_constraints_prevent_self_parent_and_reparenting(self):
        goal = self.runtime.goals.create_goal("Stable parent", "test:user")
        self_parent_id = str(uuid4())
        with self.assertRaises(sqlite3.IntegrityError):
            self.runtime.store._connection.execute(
                """INSERT INTO goals(
                    goal_id,title,status,parent_goal_id,source,created_at,updated_at,metadata_json
                ) VALUES(?,?,'pending',?,?,datetime('now'),datetime('now'),'{}')""",
                (self_parent_id, "Self", self_parent_id, "test:sql"),
            )
        child = self.runtime.goals.create_goal(
            "Child", "test:user", parent_goal_id=goal.goal_id,
        )
        with self.assertRaisesRegex(sqlite3.IntegrityError, "goal parent is immutable"):
            self.runtime.store._connection.execute(
                "UPDATE goals SET parent_goal_id=NULL WHERE goal_id=?", (child.goal_id,)
            )

    def test_terminal_parent_is_blocked_by_nonterminal_child_without_cascade(self):
        parent = self.create_active_goal("Parent")
        child = self.runtime.goals.create_goal("Child", "test:user", parent_goal_id=parent.goal_id)
        with self.assertRaisesRegex(ValueError, "дочерние цели"):
            self.runtime.goals.complete(
                parent.goal_id, "test:user", "Finish parent", str(uuid4()), "active"
            )
        with self.assertRaises(sqlite3.IntegrityError):
            self.runtime.store._connection.execute(
                "UPDATE goals SET status='completed' WHERE goal_id=?", (parent.goal_id,)
            )
        self.runtime.store._connection.rollback()
        self.assertEqual(self.runtime.goals.get_goal(parent.goal_id).status, "active")
        self.assertEqual(self.runtime.goals.get_goal(child.goal_id).status, "pending")
        active_child = self.runtime.goals.activate(
            child.goal_id, "test:user", "Start child", str(uuid4()), "pending"
        )
        self.runtime.goals.complete(
            active_child.goal_id, "test:user", "Finish child", str(uuid4()), "active"
        )
        completed_parent = self.runtime.goals.complete(
            parent.goal_id, "test:user", "Finish parent", str(uuid4()), "active"
        )
        self.assertEqual(completed_parent.status, "completed")

    def test_goal_lifecycle_timestamps_and_terminal_state(self):
        goal = self.runtime.goals.create_goal("Lifecycle", "test:user")
        active = self.runtime.goals.activate(
            goal.goal_id, "test:user", "Start", str(uuid4()), "pending"
        )
        started_at = active.started_at
        paused = self.runtime.goals.pause(
            goal.goal_id, "test:user", "Pause", str(uuid4()), "active"
        )
        resumed = self.runtime.goals.resume(
            goal.goal_id, "test:user", "Resume", str(uuid4()), "paused"
        )
        self.assertEqual(resumed.started_at, started_at)
        completed = self.runtime.goals.complete(
            goal.goal_id, "test:user", "Done", str(uuid4()), "active"
        )
        self.assertEqual(completed.status, "completed")
        self.assertIsNotNone(completed.finished_at)
        with self.assertRaises(ValueError):
            self.runtime.goals.activate(
                goal.goal_id, "test:user", "Reopen", str(uuid4()), "completed"
            )

    def test_goal_transition_is_idempotent_and_payload_conflicts_are_rejected(self):
        goal = self.runtime.goals.create_goal("Idempotency", "test:user")
        operation_id = str(uuid4())
        first = self.runtime.goals.activate(
            goal.goal_id, "test:user", "Start", operation_id, "pending"
        )
        replay = self.runtime.goals.activate(
            goal.goal_id, "test:user", "Start", operation_id, "pending"
        )
        self.assertEqual(replay.status, "active")
        self.assertEqual(len(self.runtime.goals.status_audit(goal.goal_id)), 1)
        with self.assertRaises(GoalIdempotencyConflictError):
            self.runtime.goals.activate(
                goal.goal_id, "test:user", "Different payload", operation_id, "pending"
            )

    def test_stale_goal_transition_is_rejected(self):
        goal = self.runtime.goals.create_goal("CAS", "test:user")
        self.runtime.goals.activate(
            goal.goal_id, "test:user", "Start", str(uuid4()), "pending"
        )
        with self.assertRaises(StaleGoalTransitionError):
            self.runtime.goals.cancel(
                goal.goal_id, "test:user", "Stale cancel", str(uuid4()), "pending"
            )
        self.assertEqual(self.runtime.goals.get_goal(goal.goal_id).status, "active")

    def test_concurrent_goal_transitions_allow_only_one_winner(self):
        goal = self.runtime.goals.create_goal("Concurrent", "test:user")
        barrier = Barrier(2)

        def transition(action):
            barrier.wait(timeout=5)
            try:
                if action == "activate":
                    self.runtime.goals.activate(
                        goal.goal_id, "test:race", "Race", str(uuid4()), "pending"
                    )
                else:
                    self.runtime.goals.cancel(
                        goal.goal_id, "test:race", "Race", str(uuid4()), "pending"
                    )
                return "applied"
            except StaleGoalTransitionError:
                return "stale"

        with ThreadPoolExecutor(max_workers=2) as pool:
            outcomes = list(pool.map(transition, ("activate", "cancel")))
        self.assertCountEqual(outcomes, ["applied", "stale"])
        self.assertEqual(len(self.runtime.goals.status_audit(goal.goal_id)), 1)

    def test_goal_audit_failure_rolls_back_status_change(self):
        goal = self.runtime.goals.create_goal("Rollback", "test:user")
        self.runtime.store._connection.execute(
            """CREATE TRIGGER test_fail_goal_audit
               BEFORE INSERT ON goal_status_audit
               BEGIN SELECT RAISE(ABORT, 'injected goal audit failure'); END"""
        )
        with self.assertRaisesRegex(sqlite3.IntegrityError, "injected goal audit failure"):
            self.runtime.goals.activate(
                goal.goal_id, "test:user", "Must rollback", str(uuid4()), "pending"
            )
        self.assertEqual(self.runtime.goals.get_goal(goal.goal_id).status, "pending")
        self.assertEqual(self.runtime.goals.status_audit(goal.goal_id), [])

    def test_task_goal_assignment_preserves_task_state_and_interruption_history(self):
        goal = self.create_active_goal("Task parent")
        task = self.runtime.tasks.create_task("Existing task", "test:user")
        self.runtime.tasks.activate(task.task_id)
        self.runtime.tasks.interrupt(task.task_id, "Pause for later", "test:user")
        before_history = self.runtime.tasks.interruptions(task.task_id)
        with self.assertRaisesRegex(sqlite3.IntegrityError, "provenance is required"):
            self.runtime.store._connection.execute(
                "UPDATE tasks SET goal_id=? WHERE task_id=?", (goal.goal_id, task.task_id)
            )
        self.runtime.store._connection.rollback()
        active_task = self.runtime.tasks.create_task("Active linked task", "test:user")
        self.runtime.tasks.activate(active_task.task_id)
        active_assigned = self.runtime.tasks.assign_goal(
            active_task.task_id, goal.goal_id, "user:explicit"
        )
        self.assertEqual(active_assigned.status, "active")
        assigned = self.runtime.tasks.assign_goal(task.task_id, goal.goal_id, "user:explicit")
        self.assertEqual(assigned.goal_id, goal.goal_id)
        self.assertEqual(assigned.status, "paused")
        self.assertEqual(assigned.goal_link_source, "user:explicit")
        self.assertIsNotNone(assigned.goal_linked_at)
        completed_goal = self.runtime.goals.complete(
            goal.goal_id, "test:user", "Goal completed independently", str(uuid4()), "active"
        )
        self.assertEqual(completed_goal.status, "completed")
        unchanged_task = self.runtime.tasks.get_task(task.task_id)
        self.assertEqual(unchanged_task.status, "paused")
        self.assertEqual(unchanged_task.goal_id, goal.goal_id)
        self.assertEqual(self.runtime.tasks.interruptions(task.task_id), before_history)
        unchanged_active_task = self.runtime.tasks.get_task(active_task.task_id)
        self.assertEqual(unchanged_active_task.status, "active")
        self.assertEqual(unchanged_active_task.goal_id, goal.goal_id)
        self.runtime.close()
        self.runtime = NeuroCore(self.data_dir)
        restored = self.runtime.tasks.get_task(task.task_id)
        self.assertEqual(restored.goal_id, goal.goal_id)
        self.assertEqual(restored.status, "paused")
        self.assertEqual(len(self.runtime.tasks.interruptions(task.task_id)), 1)
        restored_active_task = self.runtime.tasks.get_task(active_task.task_id)
        self.assertEqual(restored_active_task.status, "active")
        self.assertEqual(restored_active_task.goal_id, goal.goal_id)

    def test_task_cannot_be_assigned_to_missing_or_terminal_goal(self):
        task = self.runtime.tasks.create_task("Task", "test:user")
        with self.assertRaises(KeyError):
            self.runtime.tasks.assign_goal(task.task_id, "missing", "user:explicit")
        goal = self.create_active_goal()
        self.runtime.goals.complete(
            goal.goal_id, "test:user", "Done", str(uuid4()), "active"
        )
        with self.assertRaises(ValueError):
            self.runtime.tasks.assign_goal(task.task_id, goal.goal_id, "user:explicit")
        with self.assertRaises(sqlite3.IntegrityError):
            self.runtime.store._connection.execute(
                "UPDATE tasks SET goal_id=? WHERE task_id=?", (goal.goal_id, task.task_id)
            )
        self.runtime.store._connection.rollback()
        self.assertIsNone(self.runtime.tasks.get_task(task.task_id).goal_id)

    def test_task_goal_can_be_reassigned_and_explicitly_unassigned(self):
        first = self.create_active_goal("First")
        second = self.create_active_goal("Second")
        task = self.runtime.tasks.create_task("Task", "test:user")
        assigned = self.runtime.tasks.assign_goal(task.task_id, first.goal_id, "user:first")
        reassigned = self.runtime.tasks.assign_goal(task.task_id, second.goal_id, "user:second")
        self.assertEqual(reassigned.goal_id, second.goal_id)
        self.assertEqual(reassigned.goal_link_source, "user:second")
        unassigned = self.runtime.tasks.unassign_goal(task.task_id, "user:remove")
        self.assertIsNone(unassigned.goal_id)
        self.assertIsNone(unassigned.goal_link_source)
        self.assertIsNone(unassigned.goal_linked_at)
        self.assertEqual(unassigned.status, task.status)

    def test_goal_service_is_registered_as_a_real_runtime_component(self):
        self.assertEqual(self.runtime.registry.get("goals.goal_service").component_id,
                         "goals.goal_service")


if __name__ == "__main__":
    unittest.main()
