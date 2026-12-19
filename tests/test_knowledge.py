"""Knowledge tests use isolated SQLite databases and explicit user-like inputs."""
from pathlib import Path
from tempfile import TemporaryDirectory
import sqlite3
import unittest

from neurocore.core.runtime import NeuroCore
from neurocore.knowledge_models import CONCEPT_RELATION_TYPES


def _downgrade_attention_to_pre_b2(connection):
    for trigger in (
        "trg_working_items_focus_source_insert",
        "trg_working_items_focus_source_update",
        "trg_working_memory_state_active_context",
        "trg_working_context_selected_must_remain_active",
        "trg_attention_decisions_immutable_update",
        "trg_attention_decisions_immutable_delete",
    ):
        connection.execute(f"DROP TRIGGER IF EXISTS {trigger}")
    connection.execute("DROP INDEX IF EXISTS idx_attention_decisions_context")
    connection.execute("DROP TABLE IF EXISTS attention_decisions")
    connection.execute("DROP TABLE IF EXISTS working_memory_state")
    columns = {row[1] for row in connection.execute("PRAGMA table_info(working_items)")}
    if "focus_source" in columns:
        connection.execute("ALTER TABLE working_items DROP COLUMN focus_source")


def _downgrade_goals_to_pre_b1(connection):
    _downgrade_attention_to_pre_b2(connection)
    for trigger in (
        "trg_goals_parent_immutable", "trg_goals_no_terminal_parent_insert",
        "trg_goals_no_terminal_with_active_children", "trg_goals_terminal_is_final",
        "trg_tasks_goal_nonterminal_insert", "trg_tasks_goal_nonterminal_update",
        "trg_tasks_goal_provenance_insert", "trg_tasks_goal_provenance_update",
    ):
        connection.execute(f"DROP TRIGGER IF EXISTS {trigger}")
    connection.execute("DROP INDEX IF EXISTS idx_tasks_goal_id")
    connection.execute("DROP TABLE IF EXISTS goal_status_audit")
    task_columns = {row[1] for row in connection.execute("PRAGMA table_info(tasks)")}
    for column in ("goal_linked_at", "goal_link_source", "goal_id"):
        if column in task_columns:
            connection.execute(f"ALTER TABLE tasks DROP COLUMN {column}")
    connection.execute("DROP TABLE IF EXISTS goals")


def _downgrade_memory_associations_to_pre_b0(connection):
    _downgrade_goals_to_pre_b1(connection)
    connection.execute("DROP TRIGGER IF EXISTS trg_memory_links_no_legacy_insert")
    connection.execute("DROP TRIGGER IF EXISTS trg_memory_links_no_typed_to_legacy")
    connection.execute("DROP INDEX IF EXISTS uq_memory_links_typed_directed")
    connection.execute("DROP INDEX IF EXISTS uq_memory_links_typed_symmetric")
    connection.execute("DROP INDEX IF EXISTS idx_memory_link_reclassification_audit_link")
    connection.execute("DROP TABLE IF EXISTS memory_link_reclassification_audit")
    columns = {row[1] for row in connection.execute("PRAGMA table_info(memory_links)")}
    if "relation_kind" in columns:
        connection.execute("ALTER TABLE memory_links DROP COLUMN relation_kind")
    connection.execute("DROP TABLE IF EXISTS schema_migrations")


class KnowledgeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = TemporaryDirectory()
        self.data_dir = Path(self.temp_dir.name)
        self.runtime = NeuroCore(self.data_dir)

    def tearDown(self) -> None:
        self.runtime.close()
        self.temp_dir.cleanup()

    def test_concept_names_are_normalized_and_duplicates_rejected(self) -> None:
        concept = self.runtime.knowledge.create_concept("  RTX   5060 ", "test:user", "Видеокарта")
        self.assertEqual(concept.canonical_name, "RTX 5060")
        self.assertEqual(concept.normalized_name, "rtx 5060")
        self.assertIsNotNone(self.runtime.knowledge.find_concept("rtx   5060"))
        with self.assertRaises(ValueError):
            self.runtime.knowledge.create_concept("rtx 5060", "test:user")

    def test_alias_is_explicit_unique_and_resolvable(self) -> None:
        concept = self.runtime.knowledge.create_concept("RTX 5060", "test:user")
        updated = self.runtime.knowledge.add_alias(
            concept.concept_id, "GeForce 5060", "Common shortened name", "test:user",
        )
        self.assertEqual(updated.aliases, ("GeForce 5060",))
        self.assertEqual(self.runtime.knowledge.find_concept("geforce   5060").concept_id, concept.concept_id)
        other = self.runtime.knowledge.create_concept("RTX 5070", "test:user")
        with self.assertRaises(ValueError):
            self.runtime.knowledge.add_alias(other.concept_id, "GeForce 5060", "Collision", "test:user")

    def test_memory_concept_link_requires_existing_active_memory_and_provenance(self) -> None:
        memory = self.runtime.memory.create("episodic", "Установил видеокарту", "test:user")
        concept = self.runtime.knowledge.create_concept("RTX 5060", "test:user")
        link = self.runtime.knowledge.link_memory(
            memory.memory_id, concept.concept_id, "mentions", "Название указано в записи", "test:user",
        )
        self.assertEqual(link.memory_id, memory.memory_id)
        self.assertEqual(link.concept_id, concept.concept_id)
        self.assertEqual(len(self.runtime.knowledge.memory_links(concept.concept_id)), 1)
        with self.assertRaises(ValueError):
            self.runtime.knowledge.link_memory(memory.memory_id, concept.concept_id, "guessed", "reason", "test")
        self.runtime.memory.archive(memory.memory_id)
        with self.assertRaises(KeyError):
            self.runtime.knowledge.link_memory(memory.memory_id, concept.concept_id, "mentions", "reason", "test")

    def test_typed_concept_relation_requires_allowed_type_and_rationale(self) -> None:
        parent = self.runtime.knowledge.create_concept("GPU", "test:user")
        child = self.runtime.knowledge.create_concept("RTX 5060", "test:user")
        relation = self.runtime.knowledge.relate(
            child.concept_id, parent.concept_id, "is_a", "RTX 5060 is a graphics processing unit", "test:user",
        )
        self.assertEqual(relation.relation_type, "is_a")
        self.assertEqual({item.relation_type for item in self.runtime.knowledge.relations(child.concept_id)}, {"is_a"})
        self.assertEqual(CONCEPT_RELATION_TYPES, frozenset({
            "is_a", "instance_of", "part_of", "related_to", "causes", "precedes", "supports", "contradicts",
        }))
        with self.assertRaises(ValueError):
            self.runtime.knowledge.relate(child.concept_id, parent.concept_id, "invented", "reason", "test")
        with self.assertRaises(ValueError):
            self.runtime.knowledge.relate(child.concept_id, child.concept_id, "related_to", "reason", "test")
        with self.assertRaises(ValueError):
            self.runtime.knowledge.relate(child.concept_id, parent.concept_id, "is_a", "", "test")

    def test_concepts_aliases_and_relations_survive_restart(self) -> None:
        memory = self.runtime.memory.create("semantic", "RTX 5060 имеет 8 ГБ VRAM", "test:user")
        gpu = self.runtime.knowledge.create_concept("GPU", "test:user")
        card = self.runtime.knowledge.create_concept("RTX 5060", "test:user")
        self.runtime.knowledge.add_alias(card.concept_id, "GeForce 5060", "Alternative name", "test:user")
        self.runtime.knowledge.link_memory(memory.memory_id, card.concept_id, "describes", "Record describes card", "test:user")
        self.runtime.knowledge.relate(card.concept_id, gpu.concept_id, "is_a", "Card is a GPU", "test:user")
        data_dir = self.data_dir
        self.runtime.close()
        self.runtime = NeuroCore(data_dir)
        restored = self.runtime.knowledge.find_concept("geforce 5060")
        self.assertEqual(restored.canonical_name, "RTX 5060")
        self.assertEqual(len(self.runtime.knowledge.memory_links(restored.concept_id)), 1)
        self.assertEqual(len(self.runtime.knowledge.relations(restored.concept_id)), 1)

    def test_concept_graph_contains_only_persisted_concepts_and_relations(self) -> None:
        first = self.runtime.knowledge.create_concept("GPU", "test:user")
        second = self.runtime.knowledge.create_concept("RTX 5060", "test:user")
        self.runtime.knowledge.relate(second.concept_id, first.concept_id, "is_a", "Явная классификация", "test:user")
        snapshot = self.runtime.knowledge_graph.snapshot()
        self.assertEqual({node.concept_id for node in snapshot.nodes}, {first.concept_id, second.concept_id})
        self.assertEqual(len(snapshot.edges), 1)
        self.assertEqual(snapshot.edges[0].relation_type, "is_a")

    def test_v4_database_upgrade_adds_vector_index_without_changing_memories(self) -> None:
        memory = self.runtime.memory.create("semantic", "Сохраняемый текст памяти", "test:user")
        data_dir = self.data_dir
        self.runtime.close()
        connection = sqlite3.connect(data_dir / "neurocore.sqlite3")
        connection.execute("DROP TABLE IF EXISTS memory_embeddings")
        _downgrade_memory_associations_to_pre_b0(connection)
        connection.execute("UPDATE metadata SET value='4' WHERE key='schema_version'")
        connection.commit(); connection.close()
        self.runtime = NeuroCore(data_dir)
        self.assertEqual(self.runtime.memory.get(memory.memory_id).content, "Сохраняемый текст памяти")
        self.assertIsNotNone(self.runtime.store._connection.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='memory_embeddings'"
        ).fetchone())
        self.assertEqual(self.runtime.store._connection.execute(
            "SELECT value FROM metadata WHERE key='schema_version'"
        ).fetchone()[0], "13")

    def test_v5_database_upgrade_adds_consolidation_tables_without_changing_memory(self) -> None:
        memory = self.runtime.memory.create("semantic", "Сохранённое знание до обновления", "test:user")
        data_dir = self.data_dir
        self.runtime.close()
        connection = sqlite3.connect(data_dir / "neurocore.sqlite3")
        _downgrade_memory_associations_to_pre_b0(connection)
        connection.execute("UPDATE metadata SET value='5' WHERE key='schema_version'")
        connection.commit(); connection.close()
        self.runtime = NeuroCore(data_dir)
        self.assertEqual(self.runtime.memory.get(memory.memory_id).content, "Сохранённое знание до обновления")
        for table in ("knowledge_candidates", "candidate_evidence", "candidate_relations"):
            self.assertIsNotNone(self.runtime.store._connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name=?", (table,)
            ).fetchone())
        self.assertEqual(self.runtime.store._connection.execute(
            "SELECT value FROM metadata WHERE key='schema_version'"
        ).fetchone()[0], "13")

    def test_v3_database_upgrade_preserves_memories_and_associations(self) -> None:
        first = self.runtime.memory.create("episodic", "Создал запись", "test:user")
        second = self.runtime.memory.create("semantic", "Сохраняемый факт", "test:user")
        self.runtime.memory.associate(first.memory_id, second.memory_id, "related_to", "Проверка миграции", "test:user")
        data_dir = self.data_dir
        self.runtime.close()
        db_path = data_dir / "neurocore.sqlite3"
        connection = sqlite3.connect(db_path)
        for table in ("memory_embeddings", "concept_relations", "memory_concepts", "concept_aliases", "concepts"):
            connection.execute(f"DROP TABLE IF EXISTS {table}")
        _downgrade_memory_associations_to_pre_b0(connection)
        connection.execute("UPDATE metadata SET value='3' WHERE key='schema_version'")
        connection.commit(); connection.close()
        self.runtime = NeuroCore(data_dir)
        self.assertEqual(self.runtime.memory.get(first.memory_id).content, "Создал запись")
        self.assertEqual(len(self.runtime.memory.links(first.memory_id)), 1)
        self.assertEqual(self.runtime.store._connection.execute(
            "SELECT value FROM metadata WHERE key='schema_version'"
        ).fetchone()[0], "13")
        self.assertIsNotNone(self.runtime.store._connection.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='memory_embeddings'"
        ).fetchone())


if __name__ == "__main__":
    unittest.main()
