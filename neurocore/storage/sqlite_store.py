"""SQLite persistence for component topology and real runtime events."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from threading import RLock
from typing import Any

from neurocore.core.components import ComponentDescriptor
from neurocore.core.events import SystemEvent


class SQLiteStore:
    SCHEMA_VERSION = 19

    def __init__(self, database_path: Path) -> None:
        self.database_path = Path(database_path)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = RLock()
        self._connection = sqlite3.connect(self.database_path, check_same_thread=False)
        self._connection.row_factory = sqlite3.Row
        self._initialize()

    def _initialize(self) -> None:
        """Create the legacy baseline, then apply explicit forward migrations.

        Versions 1-7 predate the migration ledger. They are adopted through a
        compatibility bootstrap after a SQLite online backup. From version 7
        onward every schema change is a sequential, transactional migration.
        """
        from datetime import datetime, timezone

        with self._lock:
            tables = {
                row[0] for row in self._connection.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                ).fetchall()
            }
            existing_database = bool(tables - {"sqlite_sequence"})
            current_version = 0
            if "metadata" in tables:
                row = self._connection.execute(
                    "SELECT value FROM metadata WHERE key='schema_version'"
                ).fetchone()
                if row is not None:
                    try:
                        current_version = int(row["value"])
                    except (TypeError, ValueError) as exc:
                        raise RuntimeError("Некорректная версия схемы NEUROCORE в metadata") from exc

            if current_version > self.SCHEMA_VERSION:
                raise RuntimeError(
                    f"База NEUROCORE создана более новой версией приложения "
                    f"(schema {current_version}; поддерживается до {self.SCHEMA_VERSION}). "
                    "Обновление отменено; откат схемы запрещён."
                )

            if existing_database and current_version < self.SCHEMA_VERSION:
                stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
                backup_path = self.database_path.with_name(
                    f"{self.database_path.name}.pre-migration-{stamp}.bak"
                )
                backup = sqlite3.connect(backup_path)
                try:
                    self._connection.backup(backup)
                    backup.commit()
                    integrity = backup.execute("PRAGMA integrity_check").fetchone()[0]
                    if integrity != "ok":
                        raise RuntimeError(
                            f"Резервная копия SQLite не прошла integrity_check: {integrity}"
                        )
                except Exception:
                    backup.close()
                    try:
                        backup_path.unlink(missing_ok=True)
                    except OSError:
                        pass
                    raise
                else:
                    backup.close()

            self._connection.execute("PRAGMA foreign_keys = ON")
            # executescript commits any prior transaction, so BEGIN is part of
            # the script and deliberately remains open for the compatibility
            # ALTERs and metadata update below.
            self._connection.executescript("""BEGIN IMMEDIATE;

                CREATE TABLE IF NOT EXISTS metadata (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS components (
                    component_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    area TEXT NOT NULL,
                    component_type TEXT NOT NULL,
                    description TEXT NOT NULL,
                    status TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS connections (
                    source_id TEXT NOT NULL REFERENCES components(component_id),
                    target_id TEXT NOT NULL REFERENCES components(component_id),
                    relation_type TEXT NOT NULL,
                    PRIMARY KEY (source_id, target_id, relation_type)
                );
                CREATE TABLE IF NOT EXISTS events (
                    event_id TEXT PRIMARY KEY,
                    event_type TEXT NOT NULL,
                    source_id TEXT NOT NULL,
                    message TEXT NOT NULL,
                    occurred_at TEXT NOT NULL,
                    data_json TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_events_occurred_at ON events(occurred_at DESC);
                CREATE TABLE IF NOT EXISTS memories (
                    memory_id TEXT PRIMARY KEY,
                    memory_type TEXT NOT NULL CHECK(memory_type IN ('episodic', 'semantic')),
                    content TEXT NOT NULL,
                    source TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    tags_json TEXT NOT NULL,
                    metadata_json TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_memories_created_at ON memories(created_at DESC);
                CREATE INDEX IF NOT EXISTS idx_memories_type ON memories(memory_type);
                CREATE TABLE IF NOT EXISTS memory_audit (
                    audit_id TEXT PRIMARY KEY,
                    memory_id TEXT NOT NULL,
                    action TEXT NOT NULL,
                    actor TEXT NOT NULL,
                    occurred_at TEXT NOT NULL,
                    before_json TEXT,
                    after_json TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_memory_audit_memory ON memory_audit(memory_id, occurred_at);
                CREATE TABLE IF NOT EXISTS memory_links (
                    link_id TEXT PRIMARY KEY,
                    source_id TEXT NOT NULL REFERENCES memories(memory_id) ON DELETE CASCADE,
                    target_id TEXT NOT NULL REFERENCES memories(memory_id) ON DELETE CASCADE,
                    relation_type TEXT NOT NULL,
                    rationale TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    source TEXT NOT NULL,
                    strength REAL NOT NULL CHECK(strength >= 0.0 AND strength <= 1.0),
                    UNIQUE(source_id, target_id, relation_type),
                    CHECK(source_id <> target_id)
                );
                CREATE INDEX IF NOT EXISTS idx_memory_links_source ON memory_links(source_id);
                CREATE INDEX IF NOT EXISTS idx_memory_links_target ON memory_links(target_id);
                CREATE TABLE IF NOT EXISTS concepts (
                    concept_id TEXT PRIMARY KEY,
                    canonical_name TEXT NOT NULL,
                    normalized_name TEXT NOT NULL UNIQUE,
                    description TEXT NOT NULL DEFAULT '',
                    source TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    metadata_json TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS concept_aliases (
                    alias_id TEXT PRIMARY KEY,
                    concept_id TEXT NOT NULL REFERENCES concepts(concept_id) ON DELETE CASCADE,
                    alias TEXT NOT NULL,
                    normalized_alias TEXT NOT NULL UNIQUE,
                    rationale TEXT NOT NULL,
                    source TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_concept_aliases_concept ON concept_aliases(concept_id);
                CREATE TABLE IF NOT EXISTS memory_concepts (
                    link_id TEXT PRIMARY KEY,
                    memory_id TEXT NOT NULL REFERENCES memories(memory_id) ON DELETE CASCADE,
                    concept_id TEXT NOT NULL REFERENCES concepts(concept_id) ON DELETE CASCADE,
                    relation_type TEXT NOT NULL CHECK(relation_type IN ('mentions','describes','evidence_for','contradicts')),
                    rationale TEXT NOT NULL,
                    source TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    UNIQUE(memory_id, concept_id, relation_type)
                );
                CREATE INDEX IF NOT EXISTS idx_memory_concepts_memory ON memory_concepts(memory_id);
                CREATE INDEX IF NOT EXISTS idx_memory_concepts_concept ON memory_concepts(concept_id);
                CREATE TABLE IF NOT EXISTS concept_relations (
                    relation_id TEXT PRIMARY KEY,
                    source_concept_id TEXT NOT NULL REFERENCES concepts(concept_id) ON DELETE CASCADE,
                    target_concept_id TEXT NOT NULL REFERENCES concepts(concept_id) ON DELETE CASCADE,
                    relation_type TEXT NOT NULL CHECK(relation_type IN ('is_a','instance_of','part_of','related_to','causes','precedes','supports','contradicts')),
                    rationale TEXT NOT NULL,
                    source TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    UNIQUE(source_concept_id, target_concept_id, relation_type),
                    CHECK(source_concept_id <> target_concept_id)
                );
                CREATE INDEX IF NOT EXISTS idx_concept_relations_source ON concept_relations(source_concept_id);
                CREATE INDEX IF NOT EXISTS idx_concept_relations_target ON concept_relations(target_concept_id);
                CREATE TABLE IF NOT EXISTS memory_embeddings (
                    memory_id TEXT NOT NULL REFERENCES memories(memory_id) ON DELETE CASCADE,
                    model_name TEXT NOT NULL,
                    content_hash TEXT NOT NULL,
                    dimensions INTEGER NOT NULL CHECK(dimensions > 0),
                    vector_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY(memory_id, model_name)
                );
                CREATE INDEX IF NOT EXISTS idx_memory_embeddings_model ON memory_embeddings(model_name);
                CREATE TABLE IF NOT EXISTS knowledge_candidates (
                    candidate_id TEXT PRIMARY KEY,
                    candidate_text TEXT NOT NULL,
                    normalized_text TEXT NOT NULL,
                    candidate_type TEXT NOT NULL CHECK(candidate_type IN ('semantic_statement')),
                    status TEXT NOT NULL CHECK(status IN ('pending','accepted','rejected','deferred')),
                    rationale TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    UNIQUE(normalized_text)
                );
                CREATE TABLE IF NOT EXISTS candidate_evidence (
                    candidate_id TEXT NOT NULL REFERENCES knowledge_candidates(candidate_id) ON DELETE CASCADE,
                    memory_id TEXT NOT NULL REFERENCES memories(memory_id),
                    source_snapshot TEXT NOT NULL,
                    memory_source TEXT NOT NULL,
                    PRIMARY KEY(candidate_id, memory_id)
                );
                CREATE INDEX IF NOT EXISTS idx_candidates_status ON knowledge_candidates(status, created_at);
                CREATE INDEX IF NOT EXISTS idx_candidate_evidence_memory ON candidate_evidence(memory_id);
                CREATE TABLE IF NOT EXISTS candidate_relations (
                    relation_id TEXT PRIMARY KEY,
                    source_candidate_id TEXT NOT NULL REFERENCES knowledge_candidates(candidate_id) ON DELETE CASCADE,
                    target_candidate_id TEXT NOT NULL REFERENCES knowledge_candidates(candidate_id) ON DELETE CASCADE,
                    relation_type TEXT NOT NULL CHECK(relation_type IN ('possible_duplicate','possible_conflict')),
                    similarity REAL NOT NULL CHECK(similarity >= 0.0 AND similarity <= 1.0),
                    rationale TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    UNIQUE(source_candidate_id,target_candidate_id,relation_type),
                    CHECK(source_candidate_id <> target_candidate_id)
                );
                CREATE INDEX IF NOT EXISTS idx_candidate_relations_source ON candidate_relations(source_candidate_id);
                CREATE TABLE IF NOT EXISTS working_contexts (
                    context_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    status TEXT NOT NULL CHECK(status IN ('active','paused','closed')),
                    capacity INTEGER NOT NULL CHECK(capacity > 0),
                    source TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_working_contexts_status ON working_contexts(status, updated_at DESC);
                CREATE TABLE IF NOT EXISTS working_items (
                    item_id TEXT PRIMARY KEY,
                    context_id TEXT NOT NULL REFERENCES working_contexts(context_id) ON DELETE CASCADE,
                    item_type TEXT NOT NULL CHECK(item_type IN ('text','memory_reference')),
                    content TEXT NOT NULL,
                    source TEXT NOT NULL,
                    memory_id TEXT REFERENCES memories(memory_id),
                    priority REAL NOT NULL CHECK(priority >= 0.0 AND priority <= 1.0),
                    focused INTEGER NOT NULL DEFAULT 0 CHECK(focused IN (0,1)),
                    status TEXT NOT NULL CHECK(status IN ('active','removed')),
                    position INTEGER NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    metadata_json TEXT NOT NULL,
                    CHECK((item_type='memory_reference' AND memory_id IS NOT NULL) OR
                          (item_type='text' AND memory_id IS NULL))
                );
                CREATE INDEX IF NOT EXISTS idx_working_items_context ON working_items(context_id, status, position);
                CREATE UNIQUE INDEX IF NOT EXISTS idx_working_items_one_focus ON working_items(context_id) WHERE focused=1 AND status='active';
                CREATE TABLE IF NOT EXISTS working_routes (
                    route_id TEXT PRIMARY KEY,
                    item_id TEXT NOT NULL REFERENCES working_items(item_id),
                    destination_component_id TEXT NOT NULL REFERENCES components(component_id),
                    rationale TEXT NOT NULL,
                    event_id TEXT NOT NULL UNIQUE,
                    status TEXT NOT NULL CHECK(status IN ('emitted')),
                    created_at TEXT NOT NULL
                );
                 CREATE INDEX IF NOT EXISTS idx_working_routes_item ON working_routes(item_id, created_at DESC);
            """)
            try:
                memory_columns = {
                    row[1] for row in self._connection.execute("PRAGMA table_info(memories)")
                }
                if "deleted_at" not in memory_columns:
                    self._connection.execute("ALTER TABLE memories ADD COLUMN deleted_at TEXT")
                if "deleted_by" not in memory_columns:
                    self._connection.execute("ALTER TABLE memories ADD COLUMN deleted_by TEXT")
                if "event_date" not in memory_columns:
                    self._connection.execute("ALTER TABLE memories ADD COLUMN event_date TEXT")

                # Schema 7 is the last pre-ledger baseline. Existing versions
                # 1-6 are upgraded by the legacy compatibility DDL above.
                baseline_version = max(current_version, 7)
                self._connection.execute(
                    "INSERT INTO metadata(key, value) VALUES('schema_version', ?) "
                    "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                    (str(baseline_version),),
                )
                self._connection.commit()
            except Exception:
                self._connection.rollback()
                raise

            self._apply_migrations()

    def _apply_migrations(self) -> None:
        migrations = {
            8: self._migrate_7_to_8,
            9: self._migrate_8_to_9,
            10: self._migrate_9_to_10,
            11: self._migrate_10_to_11,
            12: self._migrate_11_to_12,
            13: self._migrate_12_to_13,
            14: self._migrate_13_to_14,
            15: self._migrate_14_to_15,
            16: self._migrate_15_to_16,
            17: self._migrate_16_to_17,
            18: self._migrate_17_to_18,
            19: self._migrate_18_to_19,
        }
        row = self._connection.execute(
            "SELECT value FROM metadata WHERE key='schema_version'"
        ).fetchone()
        version = int(row["value"]) if row else 0
        while version < self.SCHEMA_VERSION:
            target = version + 1
            migration = migrations.get(target)
            if migration is None:
                raise RuntimeError(f"Отсутствует миграция схемы {version} → {target}")
            try:
                # 0.8.0 introduces independent rollback points for each cognition block.
                # Earlier legacy migrations retain the original pre-upgrade backup.
                if version >= 10:
                    self._create_migration_backup(version)
                self._connection.execute("BEGIN IMMEDIATE")
                migration()
                self._connection.execute(
                    "UPDATE metadata SET value=? WHERE key='schema_version'", (str(target),)
                )
                self._connection.commit()
            except Exception:
                self._connection.rollback()
                raise
            version = target

    def _create_migration_backup(self, source_version: int) -> Path:
        """Create and verify an independent online backup before one migration step."""
        from datetime import datetime, timezone

        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        backup_path = self.database_path.with_name(
            f"{self.database_path.name}.pre-migration-v{source_version}-{stamp}.bak"
        )
        backup = sqlite3.connect(backup_path)
        try:
            self._connection.backup(backup)
            backup.commit()
            version_row = backup.execute(
                "SELECT value FROM metadata WHERE key='schema_version'"
            ).fetchone()
            if version_row is None or int(version_row[0]) != source_version:
                raise RuntimeError(
                    f"Резервная копия имеет неожиданную версию схемы "
                    f"(ожидалась {source_version})"
                )
            integrity = backup.execute("PRAGMA integrity_check").fetchone()[0]
            if integrity != "ok":
                raise RuntimeError(
                    f"Резервная копия schema {source_version} не прошла integrity_check: {integrity}"
                )
            foreign_key_errors = backup.execute("PRAGMA foreign_key_check").fetchall()
            if foreign_key_errors:
                raise RuntimeError(
                    f"Резервная копия schema {source_version} не прошла foreign_key_check: "
                    f"{foreign_key_errors[:5]}"
                )
        except Exception:
            backup.close()
            try:
                backup_path.unlink(missing_ok=True)
            except OSError:
                pass
            raise
        else:
            backup.close()
        return backup_path

    def _migrate_7_to_8(self) -> None:
        from datetime import datetime, timezone

        self._connection.execute(
            """CREATE TABLE IF NOT EXISTS schema_migrations (
                version INTEGER PRIMARY KEY,
                applied_at TEXT NOT NULL,
                description TEXT NOT NULL
            )"""
        )
        self._connection.execute(
            "INSERT OR IGNORE INTO schema_migrations(version, applied_at, description) "
            "VALUES(8, ?, ?)",
            (datetime.now(timezone.utc).isoformat(), "Introduce sequential migration ledger"),
        )

    def _migrate_10_to_11(self) -> None:
        """Add conservative typed-association classification without rewriting legacy data."""
        self._connection.execute(
            """ALTER TABLE memory_links
               ADD COLUMN relation_kind TEXT NOT NULL DEFAULT 'legacy_custom'
               CHECK(relation_kind IN (
                   'related_to','supports','contradicts','causes','precedes',
                   'derived_from','legacy_custom'
               ))"""
        )
        self._connection.execute(
            "UPDATE memory_links SET relation_kind='legacy_custom'"
        )
        self._connection.execute(
            """CREATE UNIQUE INDEX uq_memory_links_typed_directed
               ON memory_links(source_id, target_id, relation_kind)
               WHERE relation_kind IN ('supports','causes','precedes','derived_from')"""
        )
        self._connection.execute(
            """CREATE UNIQUE INDEX uq_memory_links_typed_symmetric
               ON memory_links(
                   CASE WHEN source_id < target_id THEN source_id ELSE target_id END,
                   CASE WHEN source_id < target_id THEN target_id ELSE source_id END,
                   relation_kind
               )
               WHERE relation_kind IN ('related_to','contradicts')"""
        )
        self._connection.execute(
            """CREATE TRIGGER trg_memory_links_no_legacy_insert
               BEFORE INSERT ON memory_links
               WHEN NEW.relation_kind='legacy_custom'
               BEGIN
                   SELECT RAISE(ABORT, 'legacy_custom is reserved for migration');
               END"""
        )
        self._connection.execute(
            """CREATE TRIGGER trg_memory_links_no_typed_to_legacy
               BEFORE UPDATE OF relation_kind ON memory_links
               WHEN OLD.relation_kind <> 'legacy_custom'
                    AND NEW.relation_kind='legacy_custom'
               BEGIN
                   SELECT RAISE(ABORT, 'typed associations cannot become legacy_custom');
               END"""
        )
        from datetime import datetime, timezone
        self._connection.execute(
            "INSERT INTO schema_migrations(version, applied_at, description) VALUES(11, ?, ?)",
            (datetime.now(timezone.utc).isoformat(),
             "Add typed memory association kinds and reclassification audit contract"),
        )
        self._connection.execute(
            """CREATE TABLE memory_link_reclassification_audit (
                audit_id TEXT PRIMARY KEY,
                operation_id TEXT NOT NULL UNIQUE,
                link_id TEXT NOT NULL REFERENCES memory_links(link_id),
                previous_relation_kind TEXT NOT NULL,
                new_relation_kind TEXT NOT NULL,
                actor TEXT NOT NULL,
                rationale TEXT NOT NULL,
                direction_confirmed INTEGER NOT NULL CHECK(direction_confirmed=1),
                occurred_at TEXT NOT NULL
            )"""
        )
        self._connection.execute(
            """CREATE INDEX idx_memory_link_reclassification_audit_link
               ON memory_link_reclassification_audit(link_id, occurred_at, audit_id)"""
        )

    def _migrate_11_to_12(self) -> None:
        """Add explicit goals and optional task-to-goal links without rewriting tasks."""
        from datetime import datetime, timezone

        self._connection.execute(
            """CREATE TABLE goals (
                goal_id TEXT PRIMARY KEY,
                title TEXT NOT NULL CHECK(length(trim(title)) > 0),
                description TEXT NOT NULL DEFAULT '',
                desired_outcome TEXT NOT NULL DEFAULT '',
                status TEXT NOT NULL CHECK(status IN (
                    'pending','active','paused','completed','cancelled'
                )),
                parent_goal_id TEXT REFERENCES goals(goal_id) ON DELETE RESTRICT,
                source TEXT NOT NULL CHECK(length(trim(source)) > 0),
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                started_at TEXT,
                finished_at TEXT,
                metadata_json TEXT NOT NULL,
                CHECK(parent_goal_id IS NULL OR parent_goal_id <> goal_id)
            )"""
        )
        self._connection.execute(
            "CREATE INDEX idx_goals_parent_goal_id ON goals(parent_goal_id)"
        )
        self._connection.execute(
            "CREATE INDEX idx_goals_status ON goals(status)"
        )
        self._connection.execute(
            "CREATE INDEX idx_goals_created_at ON goals(created_at DESC)"
        )
        self._connection.execute(
            "ALTER TABLE tasks ADD COLUMN goal_id TEXT REFERENCES goals(goal_id) ON DELETE RESTRICT"
        )
        self._connection.execute("ALTER TABLE tasks ADD COLUMN goal_link_source TEXT")
        self._connection.execute("ALTER TABLE tasks ADD COLUMN goal_linked_at TEXT")
        self._connection.execute("CREATE INDEX idx_tasks_goal_id ON tasks(goal_id)")
        self._connection.execute(
            """CREATE TRIGGER trg_tasks_goal_nonterminal_insert
               BEFORE INSERT ON tasks
               WHEN NEW.goal_id IS NOT NULL
                    AND EXISTS (
                        SELECT 1 FROM goals
                        WHERE goal_id=NEW.goal_id AND status IN ('completed','cancelled')
                    )
               BEGIN
                   SELECT RAISE(ABORT, 'task goal must be non-terminal');
               END"""
        )
        self._connection.execute(
            """CREATE TRIGGER trg_tasks_goal_nonterminal_update
               BEFORE UPDATE OF goal_id ON tasks
               WHEN NEW.goal_id IS NOT NULL
                    AND EXISTS (
                        SELECT 1 FROM goals
                        WHERE goal_id=NEW.goal_id AND status IN ('completed','cancelled')
                    )
               BEGIN
                   SELECT RAISE(ABORT, 'task goal must be non-terminal');
               END"""
        )
        self._connection.execute(
            """CREATE TRIGGER trg_tasks_goal_provenance_insert
               BEFORE INSERT ON tasks
               WHEN (NEW.goal_id IS NULL AND
                     (NEW.goal_link_source IS NOT NULL OR NEW.goal_linked_at IS NOT NULL))
                    OR (NEW.goal_id IS NOT NULL AND
                        (NEW.goal_link_source IS NULL OR length(trim(NEW.goal_link_source))=0
                         OR NEW.goal_linked_at IS NULL))
               BEGIN
                   SELECT RAISE(ABORT, 'task goal link provenance is required and must be cleared together');
               END"""
        )
        self._connection.execute(
            """CREATE TRIGGER trg_tasks_goal_provenance_update
               BEFORE UPDATE OF goal_id,goal_link_source,goal_linked_at ON tasks
               WHEN (NEW.goal_id IS NULL AND
                     (NEW.goal_link_source IS NOT NULL OR NEW.goal_linked_at IS NOT NULL))
                    OR (NEW.goal_id IS NOT NULL AND
                        (NEW.goal_link_source IS NULL OR length(trim(NEW.goal_link_source))=0
                         OR NEW.goal_linked_at IS NULL))
               BEGIN
                   SELECT RAISE(ABORT, 'task goal link provenance is required and must be cleared together');
               END"""
        )
        self._connection.execute(
            """CREATE TABLE goal_status_audit (
                audit_id TEXT PRIMARY KEY,
                operation_id TEXT NOT NULL UNIQUE,
                goal_id TEXT NOT NULL REFERENCES goals(goal_id) ON DELETE RESTRICT,
                previous_status TEXT NOT NULL,
                new_status TEXT NOT NULL,
                actor TEXT NOT NULL,
                rationale TEXT NOT NULL,
                occurred_at TEXT NOT NULL
            )"""
        )
        self._connection.execute(
            "CREATE INDEX idx_goal_status_audit_goal ON goal_status_audit(goal_id, occurred_at, audit_id)"
        )
        self._connection.execute(
            """CREATE TRIGGER trg_goals_parent_immutable
               BEFORE UPDATE OF parent_goal_id ON goals
               WHEN NEW.parent_goal_id IS NOT OLD.parent_goal_id
               BEGIN
                   SELECT RAISE(ABORT, 'goal parent is immutable');
               END"""
        )
        self._connection.execute(
            """CREATE TRIGGER trg_goals_no_terminal_parent_insert
               BEFORE INSERT ON goals
               WHEN NEW.parent_goal_id IS NOT NULL
                    AND EXISTS (
                        SELECT 1 FROM goals
                        WHERE goal_id=NEW.parent_goal_id
                          AND status IN ('completed','cancelled')
                    )
               BEGIN
                   SELECT RAISE(ABORT, 'cannot add child to terminal goal');
               END"""
        )
        self._connection.execute(
            """CREATE TRIGGER trg_goals_no_terminal_with_active_children
               BEFORE UPDATE OF status ON goals
               WHEN NEW.status IN ('completed','cancelled')
                    AND OLD.status NOT IN ('completed','cancelled')
                    AND EXISTS (
                        SELECT 1 FROM goals
                        WHERE parent_goal_id=OLD.goal_id
                          AND status NOT IN ('completed','cancelled')
                    )
               BEGIN
                   SELECT RAISE(ABORT, 'goal has non-terminal child goals');
               END"""
        )
        self._connection.execute(
            """CREATE TRIGGER trg_goals_terminal_is_final
               BEFORE UPDATE OF status ON goals
               WHEN OLD.status IN ('completed','cancelled')
                    AND NEW.status <> OLD.status
               BEGIN
                   SELECT RAISE(ABORT, 'terminal goal status cannot be reopened');
               END"""
        )
        self._connection.execute(
            "INSERT INTO schema_migrations(version, applied_at, description) VALUES(12, ?, ?)",
            (datetime.now(timezone.utc).isoformat(),
             "Add explicit goal hierarchy, lifecycle audit and optional task-goal links"),
        )

    def _migrate_12_to_13(self) -> None:
        """Add persisted current-context selection and auditable attention focus."""
        from datetime import datetime, timezone

        self._connection.execute(
            """CREATE TABLE working_memory_state (
                singleton_id INTEGER PRIMARY KEY CHECK(singleton_id = 1),
                current_context_id TEXT REFERENCES working_contexts(context_id) ON DELETE RESTRICT
            )"""
        )
        self._connection.execute(
            "INSERT INTO working_memory_state(singleton_id,current_context_id) VALUES(1,NULL)"
        )
        self._connection.execute(
            "ALTER TABLE working_items ADD COLUMN focus_source TEXT "
            "CHECK(focus_source IS NULL OR focus_source IN ('manual','automatic','legacy'))"
        )
        self._connection.execute(
            "UPDATE working_items SET focus_source='legacy' WHERE focused=1"
        )
        self._connection.execute(
            """CREATE TRIGGER trg_working_items_focus_source_insert
               BEFORE INSERT ON working_items
               WHEN (NEW.focused=1 AND NEW.focus_source IS NULL)
                    OR (NEW.focused=0 AND NEW.focus_source IS NOT NULL)
               BEGIN
                   SELECT RAISE(ABORT, 'working item focus source mismatch');
               END"""
        )
        self._connection.execute(
            """CREATE TRIGGER trg_working_items_focus_source_update
               BEFORE UPDATE OF focused,focus_source ON working_items
               WHEN (NEW.focused=1 AND NEW.focus_source IS NULL)
                    OR (NEW.focused=0 AND NEW.focus_source IS NOT NULL)
               BEGIN
                   SELECT RAISE(ABORT, 'working item focus source mismatch');
               END"""
        )
        self._connection.execute(
            """CREATE TRIGGER trg_working_memory_state_active_context
               BEFORE UPDATE OF current_context_id ON working_memory_state
               WHEN NEW.current_context_id IS NOT NULL
                    AND NOT EXISTS (
                        SELECT 1 FROM working_contexts
                        WHERE context_id=NEW.current_context_id AND status='active'
                    )
               BEGIN
                   SELECT RAISE(ABORT, 'current working context must be active');
               END"""
        )
        self._connection.execute(
            """CREATE TRIGGER trg_working_context_selected_must_remain_active
               BEFORE UPDATE OF status ON working_contexts
               WHEN NEW.status <> 'active'
                    AND EXISTS (
                        SELECT 1 FROM working_memory_state
                        WHERE singleton_id=1 AND current_context_id=OLD.context_id
                    )
               BEGIN
                   SELECT RAISE(ABORT, 'clear current context before pausing or closing it');
               END"""
        )
        self._connection.execute(
            """CREATE TABLE attention_decisions (
                decision_id TEXT PRIMARY KEY,
                context_id TEXT NOT NULL REFERENCES working_contexts(context_id) ON DELETE RESTRICT,
                selected_item_id TEXT REFERENCES working_items(item_id) ON DELETE RESTRICT,
                decision_source TEXT NOT NULL CHECK(decision_source IN ('explicit_recompute','state_change')),
                reason TEXT NOT NULL,
                candidates_json TEXT NOT NULL,
                occurred_at TEXT NOT NULL
            )"""
        )
        self._connection.execute(
            "CREATE INDEX idx_attention_decisions_context ON attention_decisions(context_id, occurred_at DESC)"
        )
        self._connection.execute(
            """CREATE TRIGGER trg_attention_decisions_immutable_update
               BEFORE UPDATE ON attention_decisions
               BEGIN
                   SELECT RAISE(ABORT, 'attention decisions are append-only');
               END"""
        )
        self._connection.execute(
            """CREATE TRIGGER trg_attention_decisions_immutable_delete
               BEFORE DELETE ON attention_decisions
               BEGIN
                   SELECT RAISE(ABORT, 'attention decisions are append-only');
               END"""
        )
        self._connection.execute(
            "INSERT INTO schema_migrations(version, applied_at, description) VALUES(13, ?, ?)",
            (datetime.now(timezone.utc).isoformat(),
             "Add current working context, focus provenance and attention decision journal"),
        )

    def _migrate_13_to_14(self) -> None:
        """Add terminal evicted items and idempotent working-memory add audit."""
        from datetime import datetime, timezone

        self._connection.execute(
            """CREATE TABLE working_items_v14 (
                item_id TEXT PRIMARY KEY,
                context_id TEXT NOT NULL REFERENCES working_contexts(context_id) ON DELETE CASCADE,
                item_type TEXT NOT NULL CHECK(item_type IN ('text','memory_reference')),
                content TEXT NOT NULL,
                source TEXT NOT NULL,
                memory_id TEXT REFERENCES memories(memory_id),
                priority REAL NOT NULL CHECK(priority >= 0.0 AND priority <= 1.0),
                focused INTEGER NOT NULL DEFAULT 0 CHECK(focused IN (0,1)),
                status TEXT NOT NULL CHECK(status IN ('active','removed','evicted')),
                position INTEGER NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                metadata_json TEXT NOT NULL,
                focus_source TEXT CHECK(focus_source IS NULL OR focus_source IN ('manual','automatic','legacy')),
                evicted_at TEXT,
                eviction_reason TEXT,
                eviction_source TEXT,
                eviction_operation_id TEXT,
                CHECK((item_type='memory_reference' AND memory_id IS NOT NULL) OR
                      (item_type='text' AND memory_id IS NULL)),
                CHECK((focused=1 AND focus_source IS NOT NULL) OR
                      (focused=0 AND focus_source IS NULL)),
                CHECK(
                    (status='evicted' AND evicted_at IS NOT NULL
                     AND length(trim(eviction_reason))>0
                     AND length(trim(eviction_source))>0
                     AND length(trim(eviction_operation_id))>0)
                    OR
                    (status<>'evicted' AND evicted_at IS NULL
                     AND eviction_reason IS NULL
                     AND eviction_source IS NULL
                     AND eviction_operation_id IS NULL)
                )
            )"""
        )
        self._connection.execute(
            """INSERT INTO working_items_v14(
                item_id,context_id,item_type,content,source,memory_id,priority,focused,status,
                position,created_at,updated_at,metadata_json,focus_source,
                evicted_at,eviction_reason,eviction_source,eviction_operation_id
            )
            SELECT item_id,context_id,item_type,content,source,memory_id,priority,focused,status,
                   position,created_at,updated_at,metadata_json,focus_source,
                   NULL,NULL,NULL,NULL
            FROM working_items"""
        )
        self._connection.execute(
            """CREATE TABLE working_routes_v14 (
                route_id TEXT PRIMARY KEY,
                item_id TEXT NOT NULL REFERENCES working_items_v14(item_id),
                destination_component_id TEXT NOT NULL REFERENCES components(component_id),
                rationale TEXT NOT NULL,
                event_id TEXT NOT NULL UNIQUE,
                status TEXT NOT NULL CHECK(status IN ('pending','emitted','failed')),
                created_at TEXT NOT NULL
            )"""
        )
        self._connection.execute(
            """INSERT INTO working_routes_v14(
                route_id,item_id,destination_component_id,rationale,event_id,status,created_at
            )
            SELECT route_id,item_id,destination_component_id,rationale,event_id,status,created_at
            FROM working_routes"""
        )
        self._connection.execute(
            """CREATE TABLE attention_decisions_v14 (
                decision_id TEXT PRIMARY KEY,
                context_id TEXT NOT NULL REFERENCES working_contexts(context_id) ON DELETE RESTRICT,
                selected_item_id TEXT REFERENCES working_items_v14(item_id) ON DELETE RESTRICT,
                decision_source TEXT NOT NULL CHECK(decision_source IN ('explicit_recompute','state_change')),
                reason TEXT NOT NULL,
                candidates_json TEXT NOT NULL,
                occurred_at TEXT NOT NULL
            )"""
        )
        self._connection.execute(
            """INSERT INTO attention_decisions_v14(
                decision_id,context_id,selected_item_id,decision_source,reason,candidates_json,occurred_at
            )
            SELECT decision_id,context_id,selected_item_id,decision_source,reason,candidates_json,occurred_at
            FROM attention_decisions"""
        )
        self._connection.execute("DROP TABLE working_routes")
        self._connection.execute("DROP TABLE attention_decisions")
        self._connection.execute("DROP TABLE working_items")
        self._connection.execute("ALTER TABLE working_items_v14 RENAME TO working_items")
        self._connection.execute("ALTER TABLE working_routes_v14 RENAME TO working_routes")
        self._connection.execute("ALTER TABLE attention_decisions_v14 RENAME TO attention_decisions")
        self._connection.execute(
            "CREATE INDEX idx_working_items_context ON working_items(context_id,status,position)"
        )
        self._connection.execute(
            "CREATE UNIQUE INDEX uq_working_items_eviction_operation "
            "ON working_items(eviction_operation_id) WHERE eviction_operation_id IS NOT NULL"
        )
        self._connection.execute(
            "CREATE UNIQUE INDEX idx_working_items_one_focus ON working_items(context_id) "
            "WHERE focused=1 AND status='active'"
        )
        self._connection.execute(
            "CREATE INDEX idx_working_routes_item ON working_routes(item_id,created_at DESC)"
        )
        self._connection.execute(
            "CREATE INDEX idx_attention_decisions_context ON attention_decisions(context_id,occurred_at DESC)"
        )
        self._connection.execute(
            """CREATE TRIGGER trg_working_items_focus_source_insert
               BEFORE INSERT ON working_items
               WHEN (NEW.focused=1 AND NEW.focus_source IS NULL)
                    OR (NEW.focused=0 AND NEW.focus_source IS NOT NULL)
               BEGIN
                   SELECT RAISE(ABORT, 'working item focus source mismatch');
               END"""
        )
        self._connection.execute(
            """CREATE TRIGGER trg_working_items_focus_source_update
               BEFORE UPDATE OF focused,focus_source ON working_items
               WHEN (NEW.focused=1 AND NEW.focus_source IS NULL)
                    OR (NEW.focused=0 AND NEW.focus_source IS NOT NULL)
               BEGIN
                   SELECT RAISE(ABORT, 'working item focus source mismatch');
               END"""
        )
        self._connection.execute(
            """CREATE TRIGGER trg_working_items_eviction_insert
               BEFORE INSERT ON working_items
               WHEN NEW.status='evicted'
               BEGIN
                   SELECT RAISE(ABORT, 'evicted items must be created through an audited eviction');
               END"""
        )
        self._connection.execute(
            """CREATE TRIGGER trg_attention_decisions_immutable_update
               BEFORE UPDATE ON attention_decisions
               BEGIN
                   SELECT RAISE(ABORT, 'attention decisions are append-only');
               END"""
        )
        self._connection.execute(
            """CREATE TRIGGER trg_attention_decisions_immutable_delete
               BEFORE DELETE ON attention_decisions
               BEGIN
                   SELECT RAISE(ABORT, 'attention decisions are append-only');
               END"""
        )
        self._connection.execute(
            """CREATE TABLE working_item_add_audit (
                operation_id TEXT PRIMARY KEY,
                item_id TEXT NOT NULL UNIQUE REFERENCES working_items(item_id) ON DELETE RESTRICT,
                context_id TEXT NOT NULL REFERENCES working_contexts(context_id) ON DELETE RESTRICT,
                evicted_item_id TEXT REFERENCES working_items(item_id) ON DELETE RESTRICT,
                source TEXT NOT NULL,
                event_id TEXT NOT NULL UNIQUE,
                payload_json TEXT NOT NULL,
                decision_json TEXT NOT NULL,
                decision TEXT NOT NULL CHECK(decision IN ('capacity_available','capacity_eviction')),
                occurred_at TEXT NOT NULL,
                CHECK((decision='capacity_eviction' AND evicted_item_id IS NOT NULL)
                      OR (decision='capacity_available' AND evicted_item_id IS NULL))
            )"""
        )
        self._connection.execute(
            "CREATE INDEX idx_working_item_add_audit_context "
            "ON working_item_add_audit(context_id,occurred_at DESC)"
        )
        self._connection.execute(
            """CREATE TRIGGER trg_working_items_eviction_terminal
               BEFORE UPDATE OF status,evicted_at,eviction_reason,eviction_source,eviction_operation_id
               ON working_items
               WHEN (OLD.status='evicted' AND (
                        NEW.status<>'evicted'
                        OR NEW.evicted_at IS NOT OLD.evicted_at
                        OR NEW.eviction_reason IS NOT OLD.eviction_reason
                        OR NEW.eviction_source IS NOT OLD.eviction_source
                        OR NEW.eviction_operation_id IS NOT OLD.eviction_operation_id
                    ))
                    OR (NEW.status='evicted' AND OLD.status<>'active')
                    OR (NEW.status='evicted' AND NOT EXISTS (
                        SELECT 1 FROM working_item_add_audit
                        WHERE operation_id=NEW.eviction_operation_id
                          AND evicted_item_id=OLD.item_id
                          AND decision='capacity_eviction'
                    ))
               BEGIN
                   SELECT RAISE(ABORT, 'evicted item status and provenance are terminal');
               END"""
        )
        self._connection.execute(
            """CREATE TRIGGER trg_working_item_add_audit_immutable_update
               BEFORE UPDATE ON working_item_add_audit
               BEGIN
                   SELECT RAISE(ABORT, 'working item add audit is append-only');
               END"""
        )
        self._connection.execute(
            """CREATE TRIGGER trg_working_item_add_audit_immutable_delete
               BEFORE DELETE ON working_item_add_audit
               BEGIN
                   SELECT RAISE(ABORT, 'working item add audit is append-only');
               END"""
        )
        self._connection.execute(
            "INSERT INTO schema_migrations(version, applied_at, description) VALUES(14, ?, ?)",
            (datetime.now(timezone.utc).isoformat(),
             "Add audited, idempotent capacity eviction to working memory"),
        )

    def _migrate_14_to_15(self) -> None:
        """Track explicit association-use evidence without changing link strength."""
        from datetime import datetime, timezone

        self._connection.execute(
            "ALTER TABLE memory_links ADD COLUMN confirmed_use_count "
            "INTEGER NOT NULL DEFAULT 0 CHECK(confirmed_use_count >= 0)"
        )
        self._connection.execute(
            "ALTER TABLE memory_links ADD COLUMN last_confirmed_use_at TEXT"
        )
        self._connection.execute(
            """CREATE TABLE association_usage_events (
                event_id TEXT PRIMARY KEY,
                operation_id TEXT NOT NULL UNIQUE,
                link_id TEXT NOT NULL REFERENCES memory_links(link_id) ON DELETE RESTRICT,
                action TEXT NOT NULL CHECK(action='user_confirmed'),
                actor TEXT NOT NULL CHECK(length(trim(actor))>0),
                rationale TEXT NOT NULL CHECK(length(trim(rationale))>0),
                payload_json TEXT NOT NULL,
                occurred_at TEXT NOT NULL
            )"""
        )
        self._connection.execute(
            "CREATE INDEX idx_association_usage_link "
            "ON association_usage_events(link_id,occurred_at DESC,event_id DESC)"
        )
        self._connection.execute(
            """CREATE TRIGGER trg_association_usage_updates_summary
               AFTER INSERT ON association_usage_events
               BEGIN
                   UPDATE memory_links
                   SET confirmed_use_count=confirmed_use_count+1,
                       last_confirmed_use_at=NEW.occurred_at
                   WHERE link_id=NEW.link_id;
               END"""
        )
        self._connection.execute(
            """CREATE TRIGGER trg_association_usage_immutable_update
               BEFORE UPDATE ON association_usage_events
               BEGIN
                   SELECT RAISE(ABORT, 'association usage events are append-only');
               END"""
        )
        self._connection.execute(
            """CREATE TRIGGER trg_association_usage_immutable_delete
               BEFORE DELETE ON association_usage_events
               BEGIN
                   SELECT RAISE(ABORT, 'association usage events are append-only');
               END"""
        )
        self._connection.execute(
            "INSERT INTO schema_migrations(version, applied_at, description) VALUES(15, ?, ?)",
            (datetime.now(timezone.utc).isoformat(),
             "Add idempotent explicit association-use evidence and summary counters"),
        )

    def _migrate_15_to_16(self) -> None:
        """Persist dialogue memory candidates and their explicit review lifecycle."""
        from datetime import datetime, timezone

        self._connection.execute(
            """CREATE TABLE dialogue_memory_candidates (
                candidate_id TEXT PRIMARY KEY,
                message_id TEXT NOT NULL,
                memory_type TEXT NOT NULL CHECK(memory_type IN ('semantic','episodic')),
                content TEXT NOT NULL CHECK(length(trim(content)) > 0),
                source TEXT NOT NULL CHECK(length(trim(source)) > 0),
                claim_json TEXT NOT NULL,
                status TEXT NOT NULL CHECK(status IN ('pending_review','deferred','accepted','rejected')),
                duplicate_ids_json TEXT NOT NULL DEFAULT '[]',
                conflict_ids_json TEXT NOT NULL DEFAULT '[]',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                decision_actor TEXT,
                decision TEXT,
                promoted_memory_id TEXT REFERENCES memories(memory_id) ON DELETE RESTRICT
            )"""
        )
        self._connection.execute(
            "CREATE INDEX idx_dialogue_memory_candidates_status "
            "ON dialogue_memory_candidates(status,created_at,candidate_id)"
        )
        self._connection.execute(
            "INSERT INTO schema_migrations(version, applied_at, description) VALUES(16, ?, ?)",
            (datetime.now(timezone.utc).isoformat(),
             "Persist provenance-backed dialogue memory candidates and review lifecycle"),
        )

    def _migrate_16_to_17(self) -> None:
        """Persist conversation messages independently from cognitive memories."""
        from datetime import datetime, timezone

        self._connection.execute(
            """CREATE TABLE conversation_messages (
                sequence INTEGER PRIMARY KEY AUTOINCREMENT,
                message_id TEXT NOT NULL UNIQUE,
                role TEXT NOT NULL CHECK(role IN ('user','assistant')),
                content TEXT NOT NULL CHECK(length(content) <= 20000),
                created_at TEXT NOT NULL,
                metadata_json TEXT NOT NULL DEFAULT '{}'
            )"""
        )
        self._connection.execute(
            "CREATE INDEX idx_conversation_messages_created "
            "ON conversation_messages(sequence)"
        )
        self._connection.execute(
            "INSERT INTO schema_migrations(version, applied_at, description) VALUES(17, ?, ?)",
            (datetime.now(timezone.utc).isoformat(),
             "Persist bounded conversation history separately from cognitive memory"),
        )

    def _migrate_17_to_18(self) -> None:
        """Add a durable, approval-gated multi-step execution ledger."""
        from datetime import datetime, timezone

        self._connection.execute(
            """CREATE TABLE execution_plans (
                plan_id TEXT PRIMARY KEY,
                intent TEXT NOT NULL CHECK(length(trim(intent)) > 0),
                rationale TEXT NOT NULL DEFAULT '',
                expected_outcome TEXT NOT NULL DEFAULT '',
                status TEXT NOT NULL CHECK(status IN (
                    'draft','active','paused','completed','failed','cancelled'
                )),
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                created_by TEXT NOT NULL,
                approved_by TEXT,
                stop_requested INTEGER NOT NULL DEFAULT 0 CHECK(stop_requested IN (0,1)),
                idempotency_key TEXT NOT NULL UNIQUE
            )"""
        )
        self._connection.execute(
            """CREATE TABLE execution_plan_steps (
                step_id TEXT PRIMARY KEY,
                plan_id TEXT NOT NULL REFERENCES execution_plans(plan_id) ON DELETE CASCADE,
                position INTEGER NOT NULL CHECK(position >= 0),
                action_type TEXT NOT NULL,
                arguments_json TEXT NOT NULL,
                intent TEXT NOT NULL,
                rationale TEXT NOT NULL,
                expected_effect TEXT NOT NULL,
                risk TEXT NOT NULL CHECK(risk IN ('low','medium','high')),
                status TEXT NOT NULL CHECK(status IN (
                    'awaiting_approval','approved','running','succeeded',
                    'failed','interrupted','skipped','cancelled'
                )),
                dependencies_json TEXT NOT NULL DEFAULT '[]',
                idempotency_key TEXT NOT NULL UNIQUE,
                operation_id TEXT NOT NULL UNIQUE,
                approved_by TEXT,
                approved_at TEXT,
                attempt_count INTEGER NOT NULL DEFAULT 0,
                result_json TEXT,
                result_id TEXT,
                error TEXT,
                started_at TEXT,
                completed_at TEXT,
                compensation_for_step_id TEXT REFERENCES execution_plan_steps(step_id),
                UNIQUE(plan_id,position)
            )"""
        )
        self._connection.execute(
            "CREATE INDEX idx_execution_plans_status ON execution_plans(status,updated_at)"
        )
        self._connection.execute(
            "CREATE INDEX idx_execution_plan_steps_plan ON execution_plan_steps(plan_id,position)"
        )
        self._connection.execute(
            "CREATE INDEX idx_execution_plan_steps_status ON execution_plan_steps(status,started_at)"
        )
        self._connection.execute(
            "INSERT INTO schema_migrations(version, applied_at, description) VALUES(18, ?, ?)",
            (datetime.now(timezone.utc).isoformat(),
             "Add durable approval-gated multi-step execution plans and operation ledger"),
        )

    def _migrate_18_to_19(self) -> None:
        """Persist explicit per-action user permissions across Runtime restarts."""
        from datetime import datetime, timezone

        self._connection.execute(
            """CREATE TABLE IF NOT EXISTS agent_action_permissions (
                action_type TEXT PRIMARY KEY,
                enabled INTEGER NOT NULL CHECK(enabled IN (0,1)),
                updated_at TEXT NOT NULL,
                actor TEXT NOT NULL
            )"""
        )
        self._connection.execute(
            "INSERT OR IGNORE INTO schema_migrations(version, applied_at, description) VALUES(19, ?, ?)",
            (datetime.now(timezone.utc).isoformat(),
             "Persist explicit per-action autonomy permissions with provenance"),
        )

    @staticmethod
    def _execution_step_from_row(row: sqlite3.Row) -> dict[str, Any]:
        item = dict(row)
        item["arguments"] = json.loads(item.pop("arguments_json"))
        item["dependencies"] = json.loads(item.pop("dependencies_json"))
        if item.get("result_json") is not None:
            item["result"] = json.loads(item.pop("result_json"))
        else:
            item.pop("result_json", None)
            item["result"] = None
        return item

    def create_execution_plan(
        self, plan: dict[str, Any], steps: list[dict[str, Any]],
    ) -> dict[str, Any]:
        if not steps or len(steps) > 10:
            raise ValueError("An execution plan must contain between 1 and 10 steps")
        with self._lock:
            prior = self._connection.execute(
                "SELECT plan_id FROM execution_plans WHERE idempotency_key=?",
                (plan["idempotency_key"],),
            ).fetchone()
            if prior is not None:
                existing = self.get_execution_plan(prior["plan_id"])
                expected = [
                    (item["position"], item["action_type"], item["arguments"],
                     item["intent"], item["rationale"], item["expected_effect"],
                     item["risk"], item["dependencies"], item.get("compensation_for_step_id"))
                    for item in steps
                ]
                actual = [
                    (item["position"], item["action_type"], item["arguments"],
                     item["intent"], item["rationale"], item["expected_effect"],
                     item["risk"], item["dependencies"], item.get("compensation_for_step_id"))
                    for item in existing["steps"]
                ]
                if (existing["intent"] == plan["intent"]
                        and existing["rationale"] == plan.get("rationale", "")
                        and existing["expected_outcome"] == plan.get("expected_outcome", "")
                        and expected == actual and existing["created_by"] == plan["created_by"]):
                    return existing
                raise ValueError("Execution plan idempotency key was reused with a different payload")
            self._connection.execute("BEGIN IMMEDIATE")
            try:
                self._connection.execute(
                    """INSERT INTO execution_plans(
                        plan_id,intent,rationale,expected_outcome,status,created_at,updated_at,
                        created_by,idempotency_key
                    ) VALUES(?,?,?,?, 'draft',?,?,?,?)""",
                    (plan["plan_id"], plan["intent"], plan.get("rationale", ""),
                     plan.get("expected_outcome", ""), plan["created_at"],
                     plan["created_at"], plan["created_by"], plan["idempotency_key"]),
                )
                for step in steps:
                    self._connection.execute(
                        """INSERT INTO execution_plan_steps(
                            step_id,plan_id,position,action_type,arguments_json,intent,rationale,
                            expected_effect,risk,status,dependencies_json,idempotency_key,
                            operation_id,compensation_for_step_id
                        ) VALUES(?,?,?,?,?,?,?,?,?,'awaiting_approval',?,?,?,?)""",
                        (step["step_id"], plan["plan_id"], step["position"], step["action_type"],
                         json.dumps(step["arguments"], ensure_ascii=False, sort_keys=True),
                         step["intent"], step["rationale"], step["expected_effect"], step["risk"],
                         json.dumps(step["dependencies"]), step["idempotency_key"],
                         step["operation_id"], step.get("compensation_for_step_id")),
                    )
                self._connection.commit()
            except Exception:
                self._connection.rollback()
                raise
        return self.get_execution_plan(plan["plan_id"])

    def get_execution_plan(self, plan_id: str) -> dict[str, Any]:
        with self._lock:
            plan = self._connection.execute(
                "SELECT * FROM execution_plans WHERE plan_id=?", (plan_id,)
            ).fetchone()
            if plan is None:
                raise KeyError(plan_id)
            steps = self._connection.execute(
                "SELECT * FROM execution_plan_steps WHERE plan_id=? ORDER BY position",
                (plan_id,),
            ).fetchall()
        return {**dict(plan), "steps": [self._execution_step_from_row(row) for row in steps]}

    def list_execution_plans(self, limit: int = 100) -> list[dict[str, Any]]:
        if not isinstance(limit, int) or not 1 <= limit <= 1000:
            raise ValueError("limit must be between 1 and 1000")
        with self._lock:
            rows = self._connection.execute(
                "SELECT plan_id FROM execution_plans ORDER BY updated_at DESC,plan_id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [self.get_execution_plan(row["plan_id"]) for row in rows]

    def approve_execution_step(self, plan_id: str, step_id: str, actor: str, approved_at: str) -> dict[str, Any]:
        with self._lock:
            self._connection.execute("BEGIN IMMEDIATE")
            try:
                plan = self._connection.execute(
                    "SELECT * FROM execution_plans WHERE plan_id=?", (plan_id,)
                ).fetchone()
                step = self._connection.execute(
                    "SELECT * FROM execution_plan_steps WHERE step_id=? AND plan_id=?",
                    (step_id, plan_id),
                ).fetchone()
                if plan is None or step is None:
                    raise KeyError(step_id)
                if plan["status"] in {"completed","failed","cancelled"}:
                    raise ValueError("Execution plan is terminal")
                if step["status"] != "awaiting_approval":
                    raise ValueError("Plan step is not awaiting approval")
                dependencies = json.loads(step["dependencies_json"])
                for dependency_id in dependencies:
                    dependency = self._connection.execute(
                        "SELECT status FROM execution_plan_steps WHERE step_id=? AND plan_id=?",
                        (dependency_id, plan_id),
                    ).fetchone()
                    if dependency is None or dependency["status"] != "succeeded":
                        raise ValueError("All dependent steps must succeed before approval")
                self._connection.execute(
                    "UPDATE execution_plan_steps SET status='approved',approved_by=?,approved_at=? WHERE step_id=?",
                    (actor, approved_at, step_id),
                )
                self._connection.execute(
                    "UPDATE execution_plans SET approved_by=COALESCE(approved_by,?),updated_at=? WHERE plan_id=?",
                    (actor, approved_at, plan_id),
                )
                self._connection.commit()
            except Exception:
                self._connection.rollback()
                raise
        return self.get_execution_plan(plan_id)

    def start_execution_step(self, plan_id: str, step_id: str, started_at: str) -> dict[str, Any]:
        with self._lock:
            self._connection.execute("BEGIN IMMEDIATE")
            try:
                plan = self._connection.execute(
                    "SELECT * FROM execution_plans WHERE plan_id=?", (plan_id,)
                ).fetchone()
                step = self._connection.execute(
                    "SELECT * FROM execution_plan_steps WHERE step_id=? AND plan_id=?",
                    (step_id, plan_id),
                ).fetchone()
                if plan is None or step is None:
                    raise KeyError(step_id)
                if plan["status"] in {"completed","failed","cancelled"} or plan["stop_requested"]:
                    raise ValueError("Execution plan is stopped or terminal")
                if step["status"] != "approved":
                    raise ValueError("Plan step requires explicit approval")
                running = self._connection.execute(
                    "SELECT 1 FROM execution_plan_steps WHERE plan_id=? AND status='running'",
                    (plan_id,),
                ).fetchone()
                if running is not None:
                    raise ValueError("Another step is already running")
                for dependency_id in json.loads(step["dependencies_json"]):
                    dependency = self._connection.execute(
                        "SELECT status FROM execution_plan_steps WHERE step_id=? AND plan_id=?",
                        (dependency_id, plan_id),
                    ).fetchone()
                    if dependency is None or dependency["status"] != "succeeded":
                        raise ValueError("All dependent steps must succeed before execution")
                self._connection.execute(
                    """UPDATE execution_plan_steps SET status='running',attempt_count=attempt_count+1,
                       started_at=?,completed_at=NULL,error=NULL WHERE step_id=?""",
                    (started_at, step_id),
                )
                self._connection.execute(
                    "UPDATE execution_plans SET status='active',updated_at=? WHERE plan_id=?",
                    (started_at, plan_id),
                )
                self._connection.commit()
            except Exception:
                self._connection.rollback()
                raise
        return self.get_execution_plan(plan_id)

    def finish_execution_step(
        self, plan_id: str, step_id: str, *, succeeded: bool, result: dict[str, Any] | None,
        result_id: str | None, error: str | None, completed_at: str,
    ) -> dict[str, Any]:
        with self._lock:
            self._connection.execute("BEGIN IMMEDIATE")
            try:
                step = self._connection.execute(
                    "SELECT status FROM execution_plan_steps WHERE step_id=? AND plan_id=?",
                    (step_id, plan_id),
                ).fetchone()
                plan = self._connection.execute(
                    "SELECT stop_requested FROM execution_plans WHERE plan_id=?", (plan_id,)
                ).fetchone()
                if step is None or plan is None:
                    raise KeyError(step_id)
                if step["status"] != "running":
                    raise ValueError("Only a running plan step can be completed")
                status = "succeeded" if succeeded else "failed"
                self._connection.execute(
                    """UPDATE execution_plan_steps SET status=?,result_json=?,result_id=?,
                       error=?,completed_at=? WHERE step_id=?""",
                    (status, json.dumps(result, ensure_ascii=False, sort_keys=True) if result is not None else None,
                     result_id, error, completed_at, step_id),
                )
                states = [
                    row["status"] for row in self._connection.execute(
                        "SELECT status FROM execution_plan_steps WHERE plan_id=? ORDER BY position",
                        (plan_id,),
                    ).fetchall()
                ]
                if not succeeded:
                    plan_status = "paused"
                elif all(value == "succeeded" for value in states):
                    plan_status = "completed"
                elif plan["stop_requested"]:
                    plan_status = "paused"
                else:
                    plan_status = "active"
                self._connection.execute(
                    "UPDATE execution_plans SET status=?,updated_at=? WHERE plan_id=?",
                    (plan_status, completed_at, plan_id),
                )
                self._connection.commit()
            except Exception:
                self._connection.rollback()
                raise
        return self.get_execution_plan(plan_id)

    def request_execution_stop(self, plan_id: str, occurred_at: str) -> dict[str, Any]:
        with self._lock:
            self._connection.execute("BEGIN IMMEDIATE")
            try:
                plan = self._connection.execute(
                    "SELECT * FROM execution_plans WHERE plan_id=?", (plan_id,)
                ).fetchone()
                if plan is None:
                    raise KeyError(plan_id)
                if plan["status"] in {"completed","failed","cancelled"}:
                    raise ValueError("Execution plan is terminal")
                running = self._connection.execute(
                    "SELECT 1 FROM execution_plan_steps WHERE plan_id=? AND status='running'",
                    (plan_id,),
                ).fetchone()
                status = "active" if running else "paused"
                self._connection.execute(
                    "UPDATE execution_plans SET stop_requested=1,status=?,updated_at=? WHERE plan_id=?",
                    (status, occurred_at, plan_id),
                )
                self._connection.commit()
            except Exception:
                self._connection.rollback()
                raise
        return self.get_execution_plan(plan_id)

    def resume_execution_plan(self, plan_id: str, occurred_at: str) -> dict[str, Any]:
        with self._lock:
            self._connection.execute("BEGIN IMMEDIATE")
            try:
                plan = self._connection.execute(
                    "SELECT status FROM execution_plans WHERE plan_id=?", (plan_id,)
                ).fetchone()
                if plan is None:
                    raise KeyError(plan_id)
                if plan["status"] != "paused":
                    raise ValueError("Only a paused plan can be resumed")
                unresolved = self._connection.execute(
                    "SELECT 1 FROM execution_plan_steps WHERE plan_id=? AND status IN ('running','interrupted')",
                    (plan_id,),
                ).fetchone()
                if unresolved:
                    raise ValueError("Resolve interrupted or running steps before resuming")
                self._connection.execute(
                    "UPDATE execution_plans SET status='active',stop_requested=0,updated_at=? WHERE plan_id=?",
                    (occurred_at, plan_id),
                )
                self._connection.commit()
            except Exception:
                self._connection.rollback()
                raise
        return self.get_execution_plan(plan_id)

    def cancel_execution_plan(self, plan_id: str, occurred_at: str) -> dict[str, Any]:
        with self._lock:
            self._connection.execute("BEGIN IMMEDIATE")
            try:
                plan = self._connection.execute(
                    "SELECT status FROM execution_plans WHERE plan_id=?", (plan_id,)
                ).fetchone()
                if plan is None:
                    raise KeyError(plan_id)
                if plan["status"] in {"completed","failed","cancelled"}:
                    raise ValueError("Execution plan is terminal")
                running = self._connection.execute(
                    "SELECT 1 FROM execution_plan_steps WHERE plan_id=? AND status='running'",
                    (plan_id,),
                ).fetchone()
                if running:
                    raise ValueError("Cannot cancel a plan while a step is running; request stop first")
                self._connection.execute(
                    """UPDATE execution_plan_steps SET status='cancelled'
                       WHERE plan_id=? AND status IN ('awaiting_approval','approved')""",
                    (plan_id,),
                )
                self._connection.execute(
                    "UPDATE execution_plans SET status='cancelled',stop_requested=1,updated_at=? WHERE plan_id=?",
                    (occurred_at, plan_id),
                )
                self._connection.commit()
            except Exception:
                self._connection.rollback()
                raise
        return self.get_execution_plan(plan_id)

    def has_running_execution_steps(self) -> bool:
        with self._lock:
            return self._connection.execute(
                "SELECT 1 FROM execution_plan_steps WHERE status='running' LIMIT 1"
            ).fetchone() is not None

    def recover_running_execution_steps(self, occurred_at: str) -> list[dict[str, Any]]:
        recovered: list[dict[str, Any]] = []
        with self._lock:
            rows = self._connection.execute(
                "SELECT plan_id,step_id FROM execution_plan_steps WHERE status='running'"
            ).fetchall()
            for row in rows:
                self._connection.execute(
                    """UPDATE execution_plan_steps SET status='interrupted',
                       error='Runtime restarted during execution; outcome is unknown',
                       completed_at=? WHERE step_id=?""",
                    (occurred_at, row["step_id"]),
                )
                self._connection.execute(
                    "UPDATE execution_plans SET status='paused',stop_requested=1,updated_at=? WHERE plan_id=?",
                    (occurred_at, row["plan_id"]),
                )
                recovered.append({"plan_id": row["plan_id"], "step_id": row["step_id"]})
            self._connection.commit()
        return recovered

    def resolve_interrupted_execution_step(
        self, plan_id: str, step_id: str, resolution: str, actor: str,
        observed_result_id: str | None, note: str, occurred_at: str,
    ) -> dict[str, Any]:
        if resolution not in {"confirm_succeeded", "confirm_failed"}:
            raise ValueError("Unsupported interrupted-step resolution")
        if not isinstance(actor, str) or not actor.strip():
            raise ValueError("A valid resolution actor is required")
        if not isinstance(note, str) or not note.strip():
            raise ValueError("A resolution note is required")
        if observed_result_id is not None and not isinstance(observed_result_id, str):
            raise ValueError("Observed result ID must be a string")
        if resolution == "confirm_succeeded" and not observed_result_id:
            raise ValueError("An observed result ID is required to confirm success")
        with self._lock:
            self._connection.execute("BEGIN IMMEDIATE")
            try:
                step = self._connection.execute(
                    "SELECT status FROM execution_plan_steps WHERE step_id=? AND plan_id=?",
                    (step_id, plan_id),
                ).fetchone()
                if step is None:
                    raise KeyError(step_id)
                if step["status"] != "interrupted":
                    raise ValueError("Only interrupted steps can be reconciled")
                status = "succeeded" if resolution == "confirm_succeeded" else "failed"
                reconciliation = {
                    "outcome_verification": {
                        "status": "human_confirmed" if resolution == "confirm_succeeded" else "human_confirmed_failed",
                        "actor": actor,
                        "note": note[:1000],
                    }
                }
                self._connection.execute(
                    """UPDATE execution_plan_steps SET status=?,result_id=?,result_json=?,error=?,completed_at=?
                       WHERE step_id=?""",
                    (
                        status, observed_result_id,
                        json.dumps(reconciliation, ensure_ascii=False, sort_keys=True),
                        None if resolution == "confirm_succeeded" else note[:1000],
                        occurred_at, step_id,
                    ),
                )
                states = [row["status"] for row in self._connection.execute(
                    "SELECT status FROM execution_plan_steps WHERE plan_id=?", (plan_id,)
                ).fetchall()]
                plan_status = "failed" if status == "failed" else (
                    "completed" if all(value == "succeeded" for value in states) else "paused"
                )
                self._connection.execute(
                    "UPDATE execution_plans SET status=?,stop_requested=1,updated_at=? WHERE plan_id=?",
                    (plan_status, occurred_at, plan_id),
                )
                self._connection.commit()
            except Exception:
                self._connection.rollback()
                raise
        return self.get_execution_plan(plan_id)

    def has_table(self, table_name: str) -> bool:
        if not isinstance(table_name, str) or not table_name.replace("_", "").isalnum():
            raise ValueError("Invalid SQLite table name")
        with self._lock:
            return self._connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
                (table_name,),
            ).fetchone() is not None

    def append_conversation_messages(
        self, messages: list[dict[str, Any]], retention_limit: int = 20000,
    ) -> None:
        if not isinstance(retention_limit, int) or not 2 <= retention_limit <= 100000 or retention_limit % 2:
            raise ValueError("retention_limit must be an even number between 2 and 100000")
        if not messages or len(messages) > 2:
            raise ValueError("A conversation append must contain one or two messages")
        if len(messages) == 2 and [item.get("role") for item in messages] != ["user", "assistant"]:
            raise ValueError("A two-message append must be a complete user/assistant turn")
        normalized = []
        for message in messages:
            message_id = message.get("message_id")
            role = message.get("role")
            content = message.get("content")
            created_at = message.get("created_at")
            metadata = message.get("metadata", {})
            if not isinstance(message_id, str) or not message_id.strip():
                raise ValueError("message_id is required")
            if role not in {"user", "assistant"}:
                raise ValueError("Unsupported conversation role")
            if not isinstance(content, str) or len(content) > 20000:
                raise ValueError("Conversation content is invalid or too long")
            if not isinstance(created_at, str) or not created_at.strip():
                raise ValueError("created_at is required")
            if not isinstance(metadata, dict):
                raise ValueError("Conversation metadata must be an object")
            normalized.append((
                message_id, role, content, created_at,
                json.dumps(metadata, ensure_ascii=False, sort_keys=True),
            ))
        with self._lock:
            self._connection.execute("BEGIN IMMEDIATE")
            try:
                self._connection.executemany(
                    """INSERT INTO conversation_messages(
                        message_id,role,content,created_at,metadata_json
                    ) VALUES(?,?,?,?,?)""",
                    normalized,
                )
                self._connection.execute(
                    """DELETE FROM conversation_messages
                       WHERE message_id IN (
                           SELECT message_id FROM conversation_messages
                           ORDER BY sequence DESC
                           LIMIT -1 OFFSET ?
                       )""",
                    (retention_limit,),
                )
                self._connection.commit()
            except Exception:
                self._connection.rollback()
                raise

    def get_conversation_message(self, message_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._connection.execute(
                "SELECT * FROM conversation_messages WHERE message_id=?",
                (message_id,),
            ).fetchone()
        if row is None:
            return None
        return {**dict(row), "metadata": json.loads(row["metadata_json"])}

    def list_conversation_messages(self, limit: int = 40) -> list[dict[str, Any]]:
        if not isinstance(limit, int) or not 1 <= limit <= 100000:
            raise ValueError("limit must be between 1 and 100000")
        with self._lock:
            rows = self._connection.execute(
                """SELECT * FROM (
                       SELECT * FROM conversation_messages
                       ORDER BY sequence DESC LIMIT ?
                   ) ORDER BY sequence""",
                (limit,),
            ).fetchall()
        return [
            {**dict(row), "metadata": json.loads(row["metadata_json"])}
            for row in rows
        ]

    def clear_conversation_messages(self) -> int:
        with self._lock:
            self._connection.execute("BEGIN IMMEDIATE")
            try:
                count = self._connection.execute(
                    "SELECT COUNT(*) FROM conversation_messages"
                ).fetchone()[0]
                self._connection.execute("DELETE FROM conversation_messages")
                self._connection.commit()
                return int(count)
            except Exception:
                self._connection.rollback()
                raise

    def create_dialogue_memory_candidate(
        self, candidate_id: str, message_id: str, memory_type: str, content: str,
        source: str, claim: dict[str, Any], duplicate_ids: list[str],
        conflict_ids: list[str], created_at: str,
    ) -> dict[str, Any]:
        with self._lock, self._connection:
            self._connection.execute(
                """INSERT INTO dialogue_memory_candidates(
                    candidate_id,message_id,memory_type,content,source,claim_json,status,
                    duplicate_ids_json,conflict_ids_json,created_at,updated_at
                ) VALUES(?,?,?,?,?,?,'pending_review',?,?,?,?)""",
                (candidate_id, message_id, memory_type, content, source,
                 json.dumps(claim, ensure_ascii=False, sort_keys=True),
                 json.dumps(duplicate_ids), json.dumps(conflict_ids), created_at, created_at),
            )
            row = self._connection.execute(
                "SELECT * FROM dialogue_memory_candidates WHERE candidate_id=?",
                (candidate_id,),
            ).fetchone()
        return self._dialogue_candidate_from_row(row)

    @staticmethod
    def _dialogue_candidate_from_row(row: sqlite3.Row) -> dict[str, Any]:
        item = dict(row)
        item["structured_claim"] = json.loads(item.pop("claim_json"))
        item["duplicate_memory_ids"] = json.loads(item.pop("duplicate_ids_json"))
        item["possible_conflict_memory_ids"] = json.loads(item.pop("conflict_ids_json"))
        item["review_required"] = item["status"] in {"pending_review", "deferred"}
        return item

    def get_dialogue_memory_candidate(self, candidate_id: str) -> dict[str, Any]:
        with self._lock:
            row = self._connection.execute(
                "SELECT * FROM dialogue_memory_candidates WHERE candidate_id=?",
                (candidate_id,),
            ).fetchone()
        if row is None:
            raise KeyError(candidate_id)
        return self._dialogue_candidate_from_row(row)

    def list_dialogue_memory_candidates(
        self, statuses: tuple[str, ...] = ("pending_review", "deferred"), limit: int = 100,
    ) -> list[dict[str, Any]]:
        if not 1 <= limit <= 1000:
            raise ValueError("limit must be between 1 and 1000")
        if not statuses or any(status not in {
            "pending_review", "deferred", "accepted", "rejected"
        } for status in statuses):
            raise ValueError("Unsupported candidate status filter")
        placeholders = ",".join("?" for _ in statuses)
        with self._lock:
            rows = self._connection.execute(
                f"SELECT * FROM dialogue_memory_candidates WHERE status IN ({placeholders}) "
                "ORDER BY created_at,candidate_id LIMIT ?",
                (*statuses, limit),
            ).fetchall()
        return [self._dialogue_candidate_from_row(row) for row in rows]

    def review_dialogue_memory_candidate(
        self, candidate_id: str, decision: str, actor: str, memory_id: str,
    ) -> tuple[dict[str, Any], Any | None, bool]:
        """Atomically record a review decision and, only on acceptance, create memory."""
        from datetime import datetime, timezone

        if not isinstance(decision, str) or decision not in {"accepted", "rejected", "deferred"}:
            raise ValueError("Unsupported dialogue memory review decision")
        if not isinstance(actor, str):
            raise ValueError("Review actor must be a string")
        actor = actor.strip()
        if not actor:
            raise ValueError("Review actor is required")
        now = datetime.now(timezone.utc).isoformat()
        with self._lock, self._connection:
            row = self._connection.execute(
                "SELECT * FROM dialogue_memory_candidates WHERE candidate_id=?",
                (candidate_id,),
            ).fetchone()
            if row is None:
                raise KeyError(candidate_id)
            if row["status"] == "accepted":
                if decision != "accepted":
                    raise ValueError("Accepted dialogue memory candidate is terminal")
                memory_row = self._connection.execute(
                    "SELECT * FROM memories WHERE memory_id=?",
                    (row["promoted_memory_id"],),
                ).fetchone()
                if memory_row is None:
                    raise RuntimeError("Accepted candidate references a missing memory")
                return self._dialogue_candidate_from_row(row), self._memory_from_row(memory_row), False
            if row["status"] == "rejected":
                if decision == "rejected":
                    return self._dialogue_candidate_from_row(row), None, False
                raise ValueError("Rejected dialogue memory candidate is terminal")
            if row["status"] not in {"pending_review", "deferred"}:
                raise ValueError("Candidate is not reviewable")
            memory = None
            promoted_memory_id = None
            if decision == "accepted":
                claim = json.loads(row["claim_json"])
                metadata = {
                    "dialogue_claim": claim,
                    "dialogue_candidate_id": candidate_id,
                    "source_message_id": row["message_id"],
                    "evidence_quote": row["content"],
                    "reviewed_by": actor,
                }
                tags = ("dialogue_intake", "user_confirmed")
                self._connection.execute(
                    """INSERT INTO memories(
                        memory_id,memory_type,content,source,created_at,tags_json,metadata_json,event_date
                    ) VALUES(?,?,?,?,?,?,?,NULL)""",
                    (memory_id, row["memory_type"], row["content"], row["source"], now,
                     json.dumps(tags), json.dumps(metadata, ensure_ascii=False, sort_keys=True)),
                )
                memory_row = self._connection.execute(
                    "SELECT * FROM memories WHERE memory_id=?", (memory_id,)
                ).fetchone()
                memory = self._memory_from_row(memory_row)
                promoted_memory_id = memory_id
            self._connection.execute(
                """UPDATE dialogue_memory_candidates
                   SET status=?,updated_at=?,decision_actor=?,decision=?,promoted_memory_id=?
                   WHERE candidate_id=?""",
                (decision, now, actor, decision, promoted_memory_id, candidate_id),
            )
            updated = self._connection.execute(
                "SELECT * FROM dialogue_memory_candidates WHERE candidate_id=?",
                (candidate_id,),
            ).fetchone()
        return self._dialogue_candidate_from_row(updated), memory, True

    def save_component(self, component: ComponentDescriptor) -> None:
        with self._lock, self._connection:
            self._connection.execute(
                """INSERT INTO components(component_id,name,area,component_type,description,status)
                   VALUES(?,?,?,?,?,?)
                   ON CONFLICT(component_id) DO UPDATE SET name=excluded.name, area=excluded.area,
                   component_type=excluded.component_type, description=excluded.description,
                   status=excluded.status""",
                (component.component_id, component.name, component.area, component.component_type,
                 component.description, component.status),
            )

    def save_connection(self, source_id: str, target_id: str, relation_type: str) -> None:
        with self._lock, self._connection:
            self._connection.execute(
                "INSERT OR IGNORE INTO connections(source_id,target_id,relation_type) VALUES(?,?,?)",
                (source_id, target_id, relation_type),
            )

    def save_event(self, event: SystemEvent) -> None:
        with self._lock, self._connection:
            self._connection.execute(
                "INSERT INTO events(event_id,event_type,source_id,message,occurred_at,data_json) VALUES(?,?,?,?,?,?)",
                (event.event_id, event.event_type, event.source_id, event.message,
                 event.occurred_at, json.dumps(event.data, ensure_ascii=False, sort_keys=True)),
            )

    def components(self, area: str | None = None) -> list[dict[str, Any]]:
        query = "SELECT * FROM components"
        params: tuple[Any, ...] = ()
        if area:
            query += " WHERE area = ?"
            params = (area,)
        query += " ORDER BY area, name"
        with self._lock:
            return [dict(row) for row in self._connection.execute(query, params).fetchall()]

    def connections(self, area: str | None = None) -> list[dict[str, Any]]:
        query = """SELECT c.* FROM connections c
                   JOIN components s ON s.component_id=c.source_id
                   JOIN components t ON t.component_id=c.target_id"""
        params: tuple[Any, ...] = ()
        if area:
            query += " WHERE s.area = ? OR t.area = ?"
            params = (area, area)
        query += " ORDER BY c.source_id, c.target_id"
        with self._lock:
            return [dict(row) for row in self._connection.execute(query, params).fetchall()]

    def event_log_stats(self) -> dict[str, Any]:
        """Return non-destructive event-journal growth diagnostics."""
        with self._lock:
            row = self._connection.execute(
                "SELECT COUNT(*) AS event_count, MIN(occurred_at) AS oldest_event, "
                "MAX(occurred_at) AS newest_event FROM events"
            ).fetchone()
            database_bytes = self.database_path.stat().st_size if self.database_path.exists() else 0
        return {
            "event_count": int(row["event_count"]),
            "oldest_event": row["oldest_event"],
            "newest_event": row["newest_event"],
            "database_bytes": database_bytes,
        }

    def recent_events(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._connection.execute(
                "SELECT * FROM events ORDER BY occurred_at DESC LIMIT ?", (limit,)
            ).fetchall()
        result = []
        for row in rows:
            item = dict(row)
            item["data"] = json.loads(item.pop("data_json"))
            result.append(item)
        return result

    def delete_cognitive_cycle_events(self) -> int:
        """Delete only the cognitive-cycle journal, preserving every other event."""
        with self._lock, self._connection:
            cursor = self._connection.execute(
                "DELETE FROM events WHERE source_id=? AND event_type GLOB 'cognition.cycle.*'",
                ("cognition.cycle_service",),
            )
            return max(0, int(cursor.rowcount))

    def create_memory(self, memory_id: str, memory_type: str, content: str, source: str,
                      tags: tuple[str, ...], metadata: dict[str, Any], created_at: str | None = None,
                      event_date: str | None = None):
        from datetime import datetime, timezone
        from neurocore.memory.models import MemoryItem
        created_at = created_at or datetime.now(timezone.utc).isoformat()
        with self._lock, self._connection:
            self._connection.execute(
                """INSERT INTO memories(memory_id,memory_type,content,source,created_at,tags_json,metadata_json,event_date)
                   VALUES(?,?,?,?,?,?,?,?)""",
                (memory_id, memory_type, content, source, created_at,
                 json.dumps(tags, ensure_ascii=False),
                 json.dumps(metadata, ensure_ascii=False, sort_keys=True), event_date),
            )
        return MemoryItem(memory_id, memory_type, content, source, created_at, tags, metadata, event_date)

    @staticmethod
    def _memory_from_row(row: sqlite3.Row):
        from neurocore.memory.models import MemoryItem
        return MemoryItem(
            memory_id=row["memory_id"], memory_type=row["memory_type"],
            content=row["content"], source=row["source"], created_at=row["created_at"],
            tags=tuple(json.loads(row["tags_json"])),
            metadata=json.loads(row["metadata_json"]),
            event_date=row["event_date"] if "event_date" in row.keys() else None,
        )

    def memory_exists(self, memory_id: str) -> bool:
        """Return whether a memory row exists, including archived records."""
        with self._lock:
            return self._connection.execute(
                "SELECT 1 FROM memories WHERE memory_id=?", (memory_id,)
            ).fetchone() is not None

    def get_memory(self, memory_id: str):
        with self._lock:
            row = self._connection.execute(
                "SELECT * FROM memories WHERE memory_id = ? AND deleted_at IS NULL", (memory_id,)
            ).fetchone()
        if row is None:
            raise KeyError(memory_id)
        return self._memory_from_row(row)

    def list_memories(self, memory_type: str | None = None, limit: int = 500):
        if limit < 1:
            raise ValueError("limit must be positive")
        query = "SELECT * FROM memories WHERE deleted_at IS NULL"
        params: tuple[Any, ...] = ()
        if memory_type:
            query += " AND memory_type = ?"
            params = (memory_type,)
        query += " ORDER BY created_at ASC, memory_id ASC LIMIT ?"
        params += (limit,)
        with self._lock:
            rows = self._connection.execute(query, params).fetchall()
        return [self._memory_from_row(row) for row in rows]

    def count_active_memories(self) -> int:
        """Count active memories without materializing their records."""
        with self._lock:
            row = self._connection.execute(
                "SELECT COUNT(*) FROM memories WHERE deleted_at IS NULL"
            ).fetchone()
        return int(row[0])

    def list_memories_page(self, after_memory_id: str | None = None,
                           limit: int = 500):
        """Return a bounded keyset page of active memories ordered by primary key."""
        if limit < 1:
            raise ValueError("limit must be positive")
        query = "SELECT * FROM memories WHERE deleted_at IS NULL"
        params: tuple[Any, ...] = ()
        if after_memory_id is not None:
            query += " AND memory_id > ?"
            params = (after_memory_id,)
        query += " ORDER BY memory_id ASC LIMIT ?"
        params += (limit,)
        with self._lock:
            rows = self._connection.execute(query, params).fetchall()
        return [self._memory_from_row(row) for row in rows]

    def search_memories(self, query: str, memory_type: str | None = None, limit: int = 100):
        if limit < 1:
            raise ValueError("limit must be positive")
        sql = "SELECT * FROM memories WHERE deleted_at IS NULL AND (content LIKE ? OR tags_json LIKE ?)"
        pattern = f"%{query}%"
        params: tuple[Any, ...] = (pattern, pattern)
        if memory_type:
            sql += " AND memory_type = ?"
            params += (memory_type,)
        sql += " ORDER BY created_at DESC LIMIT ?"
        params += (limit,)
        with self._lock:
            rows = self._connection.execute(sql, params).fetchall()
        return [self._memory_from_row(row) for row in rows]

    @staticmethod
    def _memory_payload(item: Any) -> dict[str, Any]:
        return {
            "memory_type": item.memory_type, "content": item.content,
            "source": item.source, "created_at": item.created_at,
            "event_date": item.event_date,
            "tags": list(item.tags), "metadata": item.metadata,
        }

    def update_memory(self, memory_id: str, memory_type: str, content: str, source: str,
                      tags: tuple[str, ...], metadata: dict[str, Any], event_date: str | None,
                      actor: str, audit_id: str) -> Any:
        from datetime import datetime, timezone
        from neurocore.memory.models import MemoryItem
        with self._lock, self._connection:
            row = self._connection.execute(
                "SELECT * FROM memories WHERE memory_id=? AND deleted_at IS NULL", (memory_id,)
            ).fetchone()
            if row is None:
                raise KeyError(memory_id)
            before = self._memory_from_row(row)
            after = MemoryItem(memory_id, memory_type, content, source, before.created_at,
                               tags, metadata, event_date)
            self._connection.execute(
                "UPDATE memories SET memory_type=?, content=?, source=?, event_date=?, tags_json=?, metadata_json=? WHERE memory_id=?",
                (memory_type, content, source, event_date,
                 json.dumps(tags, ensure_ascii=False),
                 json.dumps(metadata, ensure_ascii=False, sort_keys=True), memory_id),
            )
            self._connection.execute(
                "INSERT INTO memory_audit(audit_id,memory_id,action,actor,occurred_at,before_json,after_json) VALUES(?,?,?,?,?,?,?)",
                (audit_id, memory_id, "updated", actor, datetime.now(timezone.utc).isoformat(),
                 json.dumps(self._memory_payload(before), ensure_ascii=False, sort_keys=True),
                 json.dumps(self._memory_payload(after), ensure_ascii=False, sort_keys=True)),
            )
        return after

    def soft_delete_memory(self, memory_id: str, actor: str, audit_id: str) -> None:
        from datetime import datetime, timezone
        with self._lock, self._connection:
            row = self._connection.execute(
                "SELECT * FROM memories WHERE memory_id=? AND deleted_at IS NULL", (memory_id,)
            ).fetchone()
            if row is None:
                raise KeyError(memory_id)
            before = self._memory_from_row(row)
            deleted_at = datetime.now(timezone.utc).isoformat()
            self._connection.execute(
                "UPDATE memories SET deleted_at=?, deleted_by=? WHERE memory_id=?",
                (deleted_at, actor, memory_id),
            )
            self._connection.execute(
                "INSERT INTO memory_audit(audit_id,memory_id,action,actor,occurred_at,before_json,after_json) VALUES(?,?,?,?,?,?,?)",
                (audit_id, memory_id, "archived", actor, deleted_at,
                 json.dumps(self._memory_payload(before), ensure_ascii=False, sort_keys=True), None),
            )

    def memory_audit(self, memory_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._connection.execute(
                "SELECT * FROM memory_audit WHERE memory_id=? ORDER BY occurred_at, audit_id", (memory_id,)
            ).fetchall()
        result = []
        for row in rows:
            item = dict(row)
            item["before"] = json.loads(item.pop("before_json")) if item["before_json"] else None
            item["after"] = json.loads(item.pop("after_json")) if item["after_json"] else None
            result.append(item)
        return result

    def _find_memory_link_duplicate(
        self, source_id: str, target_id: str, relation_kind: str, exclude_link_id: str | None = None,
    ) -> str | None:
        symmetric = relation_kind in {"related_to", "contradicts"}
        if symmetric:
            query = (
                "SELECT link_id FROM memory_links WHERE relation_kind=? AND "
                "((source_id=? AND target_id=?) OR (source_id=? AND target_id=?))"
            )
            params: tuple[Any, ...] = (relation_kind, source_id, target_id, target_id, source_id)
        else:
            query = (
                "SELECT link_id FROM memory_links WHERE relation_kind=? AND source_id=? AND target_id=?"
            )
            params = (relation_kind, source_id, target_id)
        if exclude_link_id is not None:
            query += " AND link_id<>?"
            params += (exclude_link_id,)
        row = self._connection.execute(query + " ORDER BY created_at, link_id LIMIT 1", params).fetchone()
        if row is not None:
            return row["link_id"]
        # The pre-B0 UNIQUE(source_id,target_id,relation_type) remains active.
        row = self._connection.execute(
            "SELECT link_id FROM memory_links WHERE source_id=? AND target_id=? AND relation_type=? "
            + ("AND link_id<>? " if exclude_link_id is not None else "")
            + "ORDER BY created_at, link_id LIMIT 1",
            (source_id, target_id, relation_kind, *((exclude_link_id,) if exclude_link_id is not None else ())),
        ).fetchone()
        return row["link_id"] if row is not None else None

    def create_memory_link(self, link_id: str, source_id: str, target_id: str,
                           relation_kind: str, rationale: str, source: str, strength: float):
        from datetime import datetime, timezone
        import sqlite3
        from neurocore.memory.errors import AssociationDuplicateError
        from neurocore.memory.models import MemoryLink
        created_at = datetime.now(timezone.utc).isoformat()
        with self._lock, self._connection:
            try:
                self._connection.execute(
                    """INSERT INTO memory_links(
                           link_id,source_id,target_id,relation_type,relation_kind,rationale,
                           created_at,source,strength
                       ) VALUES(?,?,?,?,?,?,?,?,?)""",
                    (link_id, source_id, target_id, relation_kind, relation_kind,
                     rationale, created_at, source, strength),
                )
            except sqlite3.IntegrityError as exc:
                duplicate_id = self._find_memory_link_duplicate(
                    source_id, target_id, relation_kind
                )
                if duplicate_id is not None:
                    raise AssociationDuplicateError(duplicate_id) from exc
                raise
        return MemoryLink(
            link_id, source_id, target_id, relation_kind, rationale,
            created_at, source, strength, relation_kind, 0, None,
        )

    def reclassify_memory_link(
        self, link_id: str, relation_kind: str, expected_relation_kind: str,
        rationale: str, actor: str, operation_id: str, direction_confirmed: bool,
        audit_id: str,
    ):
        from datetime import datetime, timezone
        import sqlite3
        from neurocore.memory.errors import (
            AssociationDuplicateError, IdempotencyConflictError, StaleAssociationError,
        )
        from neurocore.memory.models import MemoryLink

        payload = (
            link_id, expected_relation_kind, relation_kind, actor, rationale, int(direction_confirmed),
        )
        with self._lock:
            self._connection.execute("BEGIN IMMEDIATE")
            try:
                prior = self._connection.execute(
                    "SELECT * FROM memory_link_reclassification_audit WHERE operation_id=?",
                    (operation_id,),
                ).fetchone()
                if prior is not None:
                    prior_payload = (
                        prior["link_id"], prior["previous_relation_kind"], prior["new_relation_kind"],
                        prior["actor"], prior["rationale"], prior["direction_confirmed"],
                    )
                    if prior_payload != payload:
                        raise IdempotencyConflictError(
                            "operation_id уже использован с другим payload"
                        )
                    row = self._connection.execute(
                        "SELECT * FROM memory_links WHERE link_id=?", (link_id,)
                    ).fetchone()
                    if row is None:
                        raise KeyError(link_id)
                    self._connection.commit()
                    return MemoryLink(
                        row["link_id"], row["source_id"], row["target_id"], row["relation_type"],
                        row["rationale"], row["created_at"], row["source"], row["strength"],
                        prior["new_relation_kind"], row["confirmed_use_count"] if "confirmed_use_count" in row.keys() else 0,
                        row["last_confirmed_use_at"] if "last_confirmed_use_at" in row.keys() else None,
                    ), False

                row = self._connection.execute(
                    "SELECT * FROM memory_links WHERE link_id=?", (link_id,)
                ).fetchone()
                if row is None:
                    raise KeyError(link_id)
                if row["relation_kind"] != expected_relation_kind:
                    raise StaleAssociationError(
                        f"Ожидался тип {expected_relation_kind!r}, текущий тип {row['relation_kind']!r}"
                    )
                if direction_confirmed is not True:
                    raise ValueError("Для переклассификации требуется явное подтверждение направления")
                if relation_kind != expected_relation_kind:
                    try:
                        self._connection.execute(
                            "UPDATE memory_links SET relation_kind=? WHERE link_id=?",
                            (relation_kind, link_id),
                        )
                    except sqlite3.IntegrityError as exc:
                        duplicate_id = self._find_memory_link_duplicate(
                            row["source_id"], row["target_id"], relation_kind, link_id
                        )
                        if duplicate_id is not None:
                            raise AssociationDuplicateError(duplicate_id) from exc
                        raise
                now = datetime.now(timezone.utc).isoformat()
                self._connection.execute(
                    """INSERT INTO memory_link_reclassification_audit(
                           audit_id,operation_id,link_id,previous_relation_kind,new_relation_kind,
                           actor,rationale,direction_confirmed,occurred_at
                       ) VALUES(?,?,?,?,?,?,?,?,?)""",
                    (audit_id, operation_id, link_id, expected_relation_kind, relation_kind,
                     actor, rationale, 1, now),
                )
                updated = self._connection.execute(
                    "SELECT * FROM memory_links WHERE link_id=?", (link_id,)
                ).fetchone()
                self._connection.commit()
            except Exception:
                self._connection.rollback()
                raise
        return MemoryLink(
            updated["link_id"], updated["source_id"], updated["target_id"], updated["relation_type"],
            updated["rationale"], updated["created_at"], updated["source"], updated["strength"],
            updated["relation_kind"], updated["confirmed_use_count"] if "confirmed_use_count" in updated.keys() else 0,
            updated["last_confirmed_use_at"] if "last_confirmed_use_at" in updated.keys() else None,
        ), True

    def confirm_memory_link_usage(
        self, link_id: str, action: str, actor: str, rationale: str,
        operation_id: str, event_id: str, occurred_at: str,
    ):
        import json
        from neurocore.memory.errors import AssociationUsageIdempotencyConflictError
        from neurocore.memory.models import MemoryLink

        payload = {
            "link_id": link_id, "action": action,
            "actor": actor, "rationale": rationale,
        }
        payload_json = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        with self._lock:
            self._connection.execute("BEGIN IMMEDIATE")
            try:
                prior = self._connection.execute(
                    "SELECT * FROM association_usage_events WHERE operation_id=?",
                    (operation_id,),
                ).fetchone()
                if prior is not None:
                    if prior["payload_json"] != payload_json:
                        raise AssociationUsageIdempotencyConflictError(
                            "operation_id уже использован с другим payload"
                        )
                    row = self._connection.execute(
                        "SELECT * FROM memory_links WHERE link_id=?", (link_id,)
                    ).fetchone()
                    if row is None:
                        raise KeyError(link_id)
                    self._connection.commit()
                    link = MemoryLink(
                        row["link_id"], row["source_id"], row["target_id"], row["relation_type"],
                        row["rationale"], row["created_at"], row["source"], row["strength"],
                        row["relation_kind"], row["confirmed_use_count"], row["last_confirmed_use_at"],
                    )
                    return link, False, dict(prior)

                row = self._connection.execute(
                    "SELECT * FROM memory_links WHERE link_id=?", (link_id,)
                ).fetchone()
                if row is None:
                    raise KeyError(link_id)
                self._connection.execute(
                    """INSERT INTO association_usage_events(
                        event_id,operation_id,link_id,action,actor,rationale,payload_json,occurred_at
                    ) VALUES(?,?,?,?,?,?,?,?)""",
                    (event_id, operation_id, link_id, action, actor, rationale, payload_json, occurred_at),
                )
                updated = self._connection.execute(
                    "SELECT * FROM memory_links WHERE link_id=?", (link_id,)
                ).fetchone()
                self._connection.commit()
            except Exception:
                self._connection.rollback()
                raise
        link = MemoryLink(
            updated["link_id"], updated["source_id"], updated["target_id"], updated["relation_type"],
            updated["rationale"], updated["created_at"], updated["source"], updated["strength"],
            updated["relation_kind"], updated["confirmed_use_count"], updated["last_confirmed_use_at"],
        )
        return link, True, {
            "event_id": event_id, "operation_id": operation_id, "link_id": link_id,
            "action": action, "actor": actor, "rationale": rationale, "occurred_at": occurred_at,
        }

    def association_usage_events(self, link_id: str, limit: int = 100) -> list[dict[str, Any]]:
        if not isinstance(limit, int) or limit < 1 or limit > 1000:
            raise ValueError("Лимит должен быть целым числом от 1 до 1000")
        with self._lock:
            rows = self._connection.execute(
                """SELECT * FROM association_usage_events
                   WHERE link_id=? ORDER BY occurred_at DESC,event_id DESC LIMIT ?""",
                (link_id, limit),
            ).fetchall()
        return [dict(row) for row in rows]

    def memory_link_exists(self, link_id: str) -> bool:
        with self._lock:
            return self._connection.execute(
                "SELECT 1 FROM memory_links WHERE link_id=?", (link_id,)
            ).fetchone() is not None

    def memory_link_reclassification_audit(self, link_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._connection.execute(
                "SELECT * FROM memory_link_reclassification_audit WHERE link_id=? "
                "ORDER BY occurred_at, audit_id", (link_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def memory_links(self, memory_id: str | None = None, limit: int = 1000):
        from neurocore.memory.models import MemoryLink
        if not isinstance(limit, int) or not 1 <= limit <= 1000:
            raise ValueError("limit must be between 1 and 1000")
        query = "SELECT * FROM memory_links"
        params: tuple[Any, ...] = ()
        if memory_id:
            query += " WHERE source_id = ? OR target_id = ?"
            params = (memory_id, memory_id)
        query += " ORDER BY created_at ASC, link_id ASC LIMIT ?"
        params += (limit,)
        with self._lock:
            rows = self._connection.execute(query, params).fetchall()
        return [MemoryLink(
            row["link_id"], row["source_id"], row["target_id"], row["relation_type"],
            row["rationale"], row["created_at"], row["source"], row["strength"],
            row["relation_kind"],
            row["confirmed_use_count"] if "confirmed_use_count" in row.keys() else 0,
            row["last_confirmed_use_at"] if "last_confirmed_use_at" in row.keys() else None,
        ) for row in rows]

    @staticmethod
    def _concept_from_row(row: sqlite3.Row):
        from neurocore.knowledge_models import Concept
        return Concept(
            concept_id=row["concept_id"], canonical_name=row["canonical_name"],
            normalized_name=row["normalized_name"], description=row["description"],
            source=row["source"], created_at=row["created_at"],
            aliases=tuple(row["aliases"]), metadata=json.loads(row["metadata_json"]),
        )

    def _concept_with_aliases(self, row: sqlite3.Row):
        aliases = self._connection.execute(
            "SELECT alias FROM concept_aliases WHERE concept_id=? ORDER BY alias COLLATE NOCASE",
            (row["concept_id"],),
        ).fetchall()
        values = dict(row)
        values["aliases"] = [item["alias"] for item in aliases]
        return self._concept_from_row(values)

    def create_concept(self, concept_id: str, canonical_name: str, normalized_name: str,
                       description: str, source: str, metadata: dict[str, Any]):
        from datetime import datetime, timezone
        created_at = datetime.now(timezone.utc).isoformat()
        with self._lock, self._connection:
            collision = self._connection.execute(
                "SELECT concept_id, canonical_name FROM concepts WHERE normalized_name=?",
                (normalized_name,),
            ).fetchone()
            alias_collision = self._connection.execute(
                "SELECT c.concept_id, c.canonical_name, a.alias FROM concept_aliases a "
                "JOIN concepts c ON c.concept_id=a.concept_id WHERE a.normalized_alias=?",
                (normalized_name,),
            ).fetchone()
            if collision or alias_collision:
                existing = collision or alias_collision
                raise ValueError(f"Concept name already exists or is an alias of: {existing['canonical_name']}")
            self._connection.execute(
                "INSERT INTO concepts(concept_id,canonical_name,normalized_name,description,source,created_at,metadata_json) VALUES(?,?,?,?,?,?,?)",
                (concept_id, canonical_name, normalized_name, description, source, created_at,
                 json.dumps(metadata, ensure_ascii=False, sort_keys=True)),
            )
        return self.get_concept(concept_id)

    def get_concept(self, concept_id: str):
        with self._lock:
            row = self._connection.execute("SELECT * FROM concepts WHERE concept_id=?", (concept_id,)).fetchone()
            if row is None:
                raise KeyError(concept_id)
            return self._concept_with_aliases(row)

    def find_concept(self, normalized_name: str):
        with self._lock:
            row = self._connection.execute(
                "SELECT * FROM concepts WHERE normalized_name=?", (normalized_name,),
            ).fetchone()
            if row is None:
                row = self._connection.execute(
                    "SELECT c.* FROM concept_aliases a JOIN concepts c ON c.concept_id=a.concept_id WHERE a.normalized_alias=?",
                    (normalized_name,),
                ).fetchone()
            return self._concept_with_aliases(row) if row is not None else None

    def list_concepts(self, normalized_query: str = "", limit: int = 500):
        if limit < 1:
            raise ValueError("limit must be positive")
        with self._lock:
            if normalized_query:
                rows = self._connection.execute(
                    "SELECT DISTINCT c.* FROM concepts c LEFT JOIN concept_aliases a ON a.concept_id=c.concept_id "
                    "WHERE c.normalized_name LIKE ? OR a.normalized_alias LIKE ? OR lower(c.description) LIKE ? "
                    "ORDER BY c.canonical_name COLLATE NOCASE LIMIT ?",
                    (f"%{normalized_query}%", f"%{normalized_query}%", f"%{normalized_query}%", limit),
                ).fetchall()
            else:
                rows = self._connection.execute(
                    "SELECT * FROM concepts ORDER BY canonical_name COLLATE NOCASE LIMIT ?", (limit,),
                ).fetchall()
            return [self._concept_with_aliases(row) for row in rows]

    def add_concept_alias(self, alias_id: str, concept_id: str, alias: str,
                          normalized_alias: str, rationale: str, source: str):
        from datetime import datetime, timezone
        created_at = datetime.now(timezone.utc).isoformat()
        with self._lock, self._connection:
            concept = self._connection.execute(
                "SELECT normalized_name FROM concepts WHERE concept_id=?", (concept_id,),
            ).fetchone()
            if concept is None:
                raise KeyError(concept_id)
            if concept["normalized_name"] == normalized_alias:
                raise ValueError("Alias is identical to the canonical concept name")
            canonical_collision = self._connection.execute(
                "SELECT canonical_name FROM concepts WHERE normalized_name=?", (normalized_alias,),
            ).fetchone()
            alias_collision = self._connection.execute(
                "SELECT alias FROM concept_aliases WHERE normalized_alias=?", (normalized_alias,),
            ).fetchone()
            if canonical_collision or alias_collision:
                raise ValueError("This alias is already used by another concept or alias")
            self._connection.execute(
                "INSERT INTO concept_aliases(alias_id,concept_id,alias,normalized_alias,rationale,source,created_at) VALUES(?,?,?,?,?,?,?)",
                (alias_id, concept_id, alias, normalized_alias, rationale, source, created_at),
            )

    def create_memory_concept_link(self, link_id: str, memory_id: str, concept_id: str,
                                   relation_type: str, rationale: str, source: str):
        from datetime import datetime, timezone
        from neurocore.knowledge_models import MemoryConceptLink
        created_at = datetime.now(timezone.utc).isoformat()
        with self._lock, self._connection:
            self._connection.execute(
                "INSERT INTO memory_concepts(link_id,memory_id,concept_id,relation_type,rationale,source,created_at) VALUES(?,?,?,?,?,?,?)",
                (link_id, memory_id, concept_id, relation_type, rationale, source, created_at),
            )
        return MemoryConceptLink(link_id, memory_id, concept_id, relation_type, rationale, source, created_at)

    def memory_concept_links(
        self, concept_id: str | None = None, memory_ids: list[str] | None = None,
        limit: int = 1000,
    ):
        from neurocore.knowledge_models import MemoryConceptLink
        if not isinstance(limit, int) or not 1 <= limit <= 1000:
            raise ValueError("limit must be between 1 and 1000")
        query = "SELECT * FROM memory_concepts"
        clauses = []
        params_list: list[Any] = []
        if concept_id:
            clauses.append("concept_id=?")
            params_list.append(concept_id)
        if memory_ids is not None:
            if not isinstance(memory_ids, list) or len(memory_ids) > 100:
                raise ValueError("memory_ids must be a list of at most 100 IDs")
            if not memory_ids:
                return []
            clauses.append("memory_id IN (" + ",".join("?" for _ in memory_ids) + ")")
            params_list.extend(memory_ids)
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY created_at, link_id LIMIT ?"
        params_list.append(limit)
        params = tuple(params_list)
        with self._lock:
            rows = self._connection.execute(query, params).fetchall()
        return [MemoryConceptLink(row["link_id"], row["memory_id"], row["concept_id"],
                                  row["relation_type"], row["rationale"], row["source"], row["created_at"])
                for row in rows]

    def create_concept_relation(self, relation_id: str, source_concept_id: str, target_concept_id: str,
                                relation_type: str, rationale: str, source: str):
        from datetime import datetime, timezone
        from neurocore.knowledge_models import ConceptRelation
        created_at = datetime.now(timezone.utc).isoformat()
        with self._lock, self._connection:
            self._connection.execute(
                "INSERT INTO concept_relations(relation_id,source_concept_id,target_concept_id,relation_type,rationale,source,created_at) VALUES(?,?,?,?,?,?,?)",
                (relation_id, source_concept_id, target_concept_id, relation_type, rationale, source, created_at),
            )
        return ConceptRelation(relation_id, source_concept_id, target_concept_id,
                               relation_type, rationale, source, created_at)

    def concept_relations(self, concept_id: str | None = None, limit: int = 1000):
        from neurocore.knowledge_models import ConceptRelation
        if not isinstance(limit, int) or not 1 <= limit <= 1000:
            raise ValueError("limit must be between 1 and 1000")
        query = "SELECT * FROM concept_relations"
        params: tuple[Any, ...] = ()
        if concept_id:
            query += " WHERE source_concept_id=? OR target_concept_id=?"
            params = (concept_id, concept_id)
        query += " ORDER BY created_at, relation_id LIMIT ?"
        params += (limit,)
        with self._lock:
            rows = self._connection.execute(query, params).fetchall()
        return [ConceptRelation(row["relation_id"], row["source_concept_id"], row["target_concept_id"],
                                row["relation_type"], row["rationale"], row["source"], row["created_at"])
                for row in rows]

    def save_embedding(self, memory_id: str, model_name: str, content_hash: str,
                       vector: list[float]) -> None:
        from datetime import datetime, timezone
        if not vector or any(not isinstance(value, (int, float)) for value in vector):
            raise ValueError("Embedding vector must contain numeric values")
        with self._lock, self._connection:
            exists = self._connection.execute(
                "SELECT 1 FROM memories WHERE memory_id=?", (memory_id,)
            ).fetchone()
            if exists is None:
                raise KeyError(memory_id)
            self._connection.execute(
                """INSERT INTO memory_embeddings(memory_id,model_name,content_hash,dimensions,vector_json,updated_at)
                   VALUES(?,?,?,?,?,?)
                   ON CONFLICT(memory_id,model_name) DO UPDATE SET
                   content_hash=excluded.content_hash, dimensions=excluded.dimensions,
                   vector_json=excluded.vector_json, updated_at=excluded.updated_at""",
                (memory_id, model_name, content_hash, len(vector),
                 json.dumps([float(value) for value in vector], separators=(",", ":"), allow_nan=False),
                 datetime.now(timezone.utc).isoformat()),
            )

    def save_embeddings_batch(
        self, embeddings: list[tuple[str, str, str, list[float]]]
    ) -> None:
        """Persist a bounded batch of vectors in one SQLite transaction."""
        if not embeddings:
            return
        from datetime import datetime, timezone
        now = datetime.now(timezone.utc).isoformat()
        rows = []
        for memory_id, model_name, content_hash, vector in embeddings:
            if not vector or any(not isinstance(value, (int, float)) for value in vector):
                raise ValueError("Embedding vector must contain numeric values")
            vector_json = json.dumps(
                [float(value) for value in vector],
                separators=(",", ":"), allow_nan=False,
            )
            rows.append((
                memory_id, model_name, content_hash, len(vector), vector_json, now,
            ))
        with self._lock, self._connection:
            self._connection.executemany(
                """INSERT INTO memory_embeddings(
                       memory_id,model_name,content_hash,dimensions,vector_json,updated_at
                   ) VALUES(?,?,?,?,?,?)
                   ON CONFLICT(memory_id,model_name) DO UPDATE SET
                   content_hash=excluded.content_hash, dimensions=excluded.dimensions,
                   vector_json=excluded.vector_json, updated_at=excluded.updated_at""",
                rows,
            )

    def has_current_embedding(self, memory_id: str, model_name: str, content_hash: str) -> bool:
        with self._lock:
            row = self._connection.execute(
                "SELECT 1 FROM memory_embeddings WHERE memory_id=? AND model_name=? AND content_hash=?",
                (memory_id, model_name, content_hash),
            ).fetchone()
        return row is not None

    def count_embeddings(self, model_name: str) -> int:
        with self._lock:
            return int(self._connection.execute(
                "SELECT COUNT(*) FROM memory_embeddings WHERE model_name=?", (model_name,)
            ).fetchone()[0])

    def count_current_embeddings(self, model_name: str, current_hashes: dict[str, str]) -> int:
        if not current_hashes:
            return 0
        with self._lock:
            rows = self._connection.execute(
                "SELECT memory_id,content_hash FROM memory_embeddings WHERE model_name=?", (model_name,)
            ).fetchall()
        return sum(1 for row in rows if current_hashes.get(row["memory_id"]) == row["content_hash"])

    def current_embedding_hashes_for_batch(
        self, model_name: str, memory_ids: list[str]
    ) -> dict[str, str]:
        """Fetch indexed hashes for a bounded set of memory IDs."""
        if not memory_ids:
            return {}
        placeholders = ",".join("?" for _ in memory_ids)
        with self._lock:
            rows = self._connection.execute(
                f"SELECT memory_id,content_hash FROM memory_embeddings "
                f"WHERE model_name=? AND memory_id IN ({placeholders})",
                (model_name, *memory_ids),
            ).fetchall()
        return {row["memory_id"]: row["content_hash"] for row in rows}

    def count_current_embeddings_for_batch(
        self, model_name: str, current_hashes: dict[str, str]
    ) -> int:
        existing = self.current_embedding_hashes_for_batch(
            model_name, list(current_hashes)
        )
        return sum(
            1 for memory_id, digest in current_hashes.items()
            if existing.get(memory_id) == digest
        )

    def list_embeddings(self, model_name: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._connection.execute(
                "SELECT memory_id,model_name,content_hash,dimensions,vector_json,updated_at "
                "FROM memory_embeddings WHERE model_name=? ORDER BY memory_id", (model_name,)
            ).fetchall()
        return [{**dict(row), "vector": json.loads(row["vector_json"])} for row in rows]

    def list_active_memory_embeddings_page(
        self, model_name: str, after_memory_id: str | None = None, limit: int = 500
    ) -> list[dict[str, Any]]:
        """Return active memory/vector pairs in bounded primary-key pages."""
        if limit < 1:
            raise ValueError("limit must be positive")
        query = (
            "SELECT m.*, e.content_hash AS embedding_content_hash, "
            "e.dimensions AS embedding_dimensions, e.vector_json AS embedding_vector_json "
            "FROM memory_embeddings e "
            "JOIN memories m ON m.memory_id=e.memory_id "
            "WHERE e.model_name=? AND m.deleted_at IS NULL"
        )
        params: tuple[Any, ...] = (model_name,)
        if after_memory_id is not None:
            query += " AND e.memory_id > ?"
            params += (after_memory_id,)
        query += " ORDER BY e.memory_id ASC LIMIT ?"
        params += (limit,)
        with self._lock:
            rows = self._connection.execute(query, params).fetchall()
        return [
            {
                "memory": self._memory_from_row(row),
                "content_hash": row["embedding_content_hash"],
                "dimensions": row["embedding_dimensions"],
                "vector_json": row["embedding_vector_json"],
            }
            for row in rows
        ]

    def create_knowledge_candidate(self, candidate_id: str, text: str, normalized: str,
                                   candidate_type: str, rationale: str, memory_id: str,
                                   source_snapshot: str, memory_source: str) -> bool:
        from datetime import datetime, timezone
        now = datetime.now(timezone.utc).isoformat()
        with self._lock, self._connection:
            existing = self._connection.execute(
                "SELECT candidate_id FROM knowledge_candidates WHERE normalized_text=?", (normalized,)
            ).fetchone()
            if existing:
                candidate_id = existing["candidate_id"]
                cursor = self._connection.execute(
                    "INSERT OR IGNORE INTO candidate_evidence(candidate_id,memory_id,source_snapshot,memory_source) VALUES(?,?,?,?)",
                    (candidate_id, memory_id, source_snapshot, memory_source),
                )
                return "evidence_added" if cursor.rowcount else "unchanged"
            self._connection.execute(
                "INSERT INTO knowledge_candidates(candidate_id,candidate_text,normalized_text,candidate_type,status,rationale,created_at,updated_at) VALUES(?,?,?,?,?,?,?,?)",
                (candidate_id, text, normalized, candidate_type, "pending", rationale, now, now),
            )
            self._connection.execute(
                "INSERT INTO candidate_evidence(candidate_id,memory_id,source_snapshot,memory_source) VALUES(?,?,?,?)",
                (candidate_id, memory_id, source_snapshot, memory_source),
            )
            return "created"

    def list_knowledge_candidates(self, status: str | None = None):
        query = "SELECT * FROM knowledge_candidates"
        params = ()
        if status:
            query += " WHERE status=?"
            params = (status,)
        query += " ORDER BY created_at DESC, candidate_id"
        with self._lock:
            rows = self._connection.execute(query, params).fetchall()
            result = []
            for row in rows:
                item = dict(row)
                evidence = self._connection.execute(
                    "SELECT ce.memory_id, ce.source_snapshot, ce.memory_source, m.memory_type, m.created_at, m.deleted_at "
                    "FROM candidate_evidence ce JOIN memories m ON m.memory_id=ce.memory_id "
                    "WHERE ce.candidate_id=? ORDER BY m.created_at, ce.memory_id", (row["candidate_id"],)
                ).fetchall()
                item["evidence"] = [dict(value) for value in evidence]
                result.append(item)
            return result

    def replace_candidate_relations(self, relations: list[dict[str, Any]]) -> None:
        from datetime import datetime, timezone
        now = datetime.now(timezone.utc).isoformat()
        with self._lock, self._connection:
            self._connection.execute("DELETE FROM candidate_relations")
            for relation in relations:
                self._connection.execute(
                    "INSERT INTO candidate_relations(relation_id,source_candidate_id,target_candidate_id,relation_type,similarity,rationale,created_at) VALUES(?,?,?,?,?,?,?)",
                    (relation["relation_id"], relation["source_candidate_id"], relation["target_candidate_id"],
                     relation["relation_type"], relation["similarity"], relation["rationale"], now),
                )

    def candidate_relations(self, candidate_id: str | None = None):
        query = "SELECT * FROM candidate_relations"
        params = ()
        if candidate_id:
            query += " WHERE source_candidate_id=? OR target_candidate_id=?"
            params = (candidate_id, candidate_id)
        query += " ORDER BY similarity DESC, relation_id"
        with self._lock:
            return [dict(row) for row in self._connection.execute(query, params).fetchall()]

    def update_candidate_status(self, candidate_id: str, status: str):
        from datetime import datetime, timezone
        if status not in {"pending", "accepted", "rejected", "deferred"}:
            raise ValueError("Unsupported candidate status")
        with self._lock, self._connection:
            cursor = self._connection.execute(
                "UPDATE knowledge_candidates SET status=?, updated_at=? WHERE candidate_id=?",
                (status, datetime.now(timezone.utc).isoformat(), candidate_id),
            )
            if cursor.rowcount != 1:
                raise KeyError(candidate_id)
            row = self._connection.execute(
                "SELECT * FROM knowledge_candidates WHERE candidate_id=?", (candidate_id,)
            ).fetchone()
            return dict(row)

    def _migrate_8_to_9(self) -> None:
        from datetime import datetime, timezone

        # Use execute(), not executescript(): executescript would implicitly
        # commit the surrounding migration transaction.
        self._connection.execute(
            """CREATE TABLE IF NOT EXISTS tasks (
                task_id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                description TEXT NOT NULL DEFAULT '',
                status TEXT NOT NULL CHECK(status IN ('pending','active','paused','completed','cancelled')),
                priority REAL NOT NULL CHECK(priority >= 0.0 AND priority <= 1.0),
                source TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                started_at TEXT,
                finished_at TEXT,
                metadata_json TEXT NOT NULL
            )"""
        )
        self._connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_tasks_status_priority "
            "ON tasks(status, priority DESC, updated_at DESC)"
        )
        self._connection.execute(
            """CREATE TABLE IF NOT EXISTS task_interruptions (
                interruption_id TEXT PRIMARY KEY,
                task_id TEXT NOT NULL REFERENCES tasks(task_id),
                reason TEXT NOT NULL,
                source TEXT NOT NULL,
                status TEXT NOT NULL CHECK(status IN ('open','resumed','dismissed')),
                occurred_at TEXT NOT NULL,
                resolved_at TEXT
            )"""
        )
        self._connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_task_interruptions_task "
            "ON task_interruptions(task_id, occurred_at DESC)"
        )
        context_columns = {
            row[1] for row in self._connection.execute("PRAGMA table_info(working_contexts)")
        }
        if "task_id" not in context_columns:
            self._connection.execute(
                "ALTER TABLE working_contexts ADD COLUMN task_id TEXT REFERENCES tasks(task_id)"
            )
        self._connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_working_contexts_task ON working_contexts(task_id)"
        )
        self._connection.execute(
            "INSERT OR IGNORE INTO schema_migrations(version, applied_at, description) "
            "VALUES(9, ?, ?)",
            (datetime.now(timezone.utc).isoformat(), "Add persistent tasks and interruption history"),
        )

    def _migrate_9_to_10(self) -> None:
        from datetime import datetime, timezone

        # Rebuild the route table so its state reflects actual dispatch outcome.
        # Existing v9 rows were recorded as emitted and remain so after upgrade.
        self._connection.execute("ALTER TABLE working_routes RENAME TO working_routes_v9")
        self._connection.execute(
            """CREATE TABLE working_routes (
                route_id TEXT PRIMARY KEY,
                item_id TEXT NOT NULL REFERENCES working_items(item_id),
                destination_component_id TEXT NOT NULL REFERENCES components(component_id),
                rationale TEXT NOT NULL,
                event_id TEXT NOT NULL UNIQUE,
                status TEXT NOT NULL CHECK(status IN ('pending','emitted','failed')),
                created_at TEXT NOT NULL
            )"""
        )
        self._connection.execute(
            """INSERT INTO working_routes(
                route_id,item_id,destination_component_id,rationale,event_id,status,created_at
            )
            SELECT route_id,item_id,destination_component_id,rationale,event_id,status,created_at
            FROM working_routes_v9"""
        )
        self._connection.execute("DROP TABLE working_routes_v9")
        self._connection.execute(
            "CREATE INDEX idx_working_routes_item ON working_routes(item_id, created_at DESC)"
        )
        self._connection.execute(
            "INSERT OR IGNORE INTO schema_migrations(version, applied_at, description) "
            "VALUES(10, ?, ?)",
            (datetime.now(timezone.utc).isoformat(),
             "Track pending, emitted and failed working-memory route dispatches"),
        )

    @staticmethod
    def _goal_from_row(row: sqlite3.Row) -> dict[str, Any]:
        item = dict(row)
        item["metadata"] = json.loads(item.pop("metadata_json"))
        return item

    def create_goal(self, goal_id: str, title: str, description: str,
                    desired_outcome: str, parent_goal_id: str | None,
                    source: str, metadata: dict[str, Any]) -> dict[str, Any]:
        from datetime import datetime, timezone
        now = datetime.now(timezone.utc).isoformat()
        with self._lock, self._connection:
            self._connection.execute(
                """INSERT INTO goals(
                    goal_id,title,description,desired_outcome,status,parent_goal_id,
                    source,created_at,updated_at,metadata_json
                ) VALUES(?,?,?,?, 'pending', ?,?,?,?,?)""",
                (goal_id, title, description, desired_outcome, parent_goal_id,
                 source, now, now, json.dumps(metadata, ensure_ascii=False, sort_keys=True)),
            )
            row = self._connection.execute(
                "SELECT * FROM goals WHERE goal_id=?", (goal_id,)
            ).fetchone()
        return self._goal_from_row(row)

    def get_goal(self, goal_id: str) -> dict[str, Any]:
        with self._lock:
            row = self._connection.execute(
                "SELECT * FROM goals WHERE goal_id=?", (goal_id,)
            ).fetchone()
        if row is None:
            raise KeyError(goal_id)
        return self._goal_from_row(row)

    def list_goals(self, status: str | None = None, limit: int = 100,
                   parent_goal_id: str | None = None) -> list[dict[str, Any]]:
        if limit < 1:
            raise ValueError("limit must be positive")
        query = "SELECT * FROM goals"
        clauses: list[str] = []
        params: tuple[Any, ...] = ()
        if status is not None:
            clauses.append("status=?")
            params += (status,)
        if parent_goal_id is not None:
            clauses.append("parent_goal_id=?")
            params += (parent_goal_id,)
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += (
            " ORDER BY CASE status WHEN 'active' THEN 0 WHEN 'paused' THEN 1 "
            "WHEN 'pending' THEN 2 ELSE 3 END, created_at, goal_id LIMIT ?"
        )
        params += (limit,)
        with self._lock:
            rows = self._connection.execute(query, params).fetchall()
        return [self._goal_from_row(row) for row in rows]

    def goal_children(self, goal_id: str) -> list[dict[str, Any]]:
        self.get_goal(goal_id)
        with self._lock:
            rows = self._connection.execute(
                "SELECT * FROM goals WHERE parent_goal_id=? ORDER BY created_at,goal_id",
                (goal_id,),
            ).fetchall()
        return [self._goal_from_row(row) for row in rows]

    def update_goal(self, goal_id: str, title: str, description: str,
                    desired_outcome: str, metadata: dict[str, Any]) -> dict[str, Any]:
        from datetime import datetime, timezone
        with self._lock, self._connection:
            row = self._connection.execute(
                "SELECT status FROM goals WHERE goal_id=?", (goal_id,)
            ).fetchone()
            if row is None:
                raise KeyError(goal_id)
            if row["status"] in {"completed", "cancelled"}:
                raise ValueError("Terminal goals cannot be edited")
            cursor = self._connection.execute(
                """UPDATE goals SET title=?,description=?,desired_outcome=?,
                   metadata_json=?,updated_at=? WHERE goal_id=? AND status NOT IN ('completed','cancelled')""",
                (title, description, desired_outcome,
                 json.dumps(metadata, ensure_ascii=False, sort_keys=True),
                 datetime.now(timezone.utc).isoformat(), goal_id),
            )
            if cursor.rowcount != 1:
                raise ValueError("Terminal goals cannot be edited")
            updated = self._connection.execute(
                "SELECT * FROM goals WHERE goal_id=?", (goal_id,)
            ).fetchone()
        return self._goal_from_row(updated)

    def transition_goal(self, goal_id: str, expected_status: str, new_status: str,
                        actor: str, rationale: str, operation_id: str,
                        audit_id: str) -> tuple[dict[str, Any], bool]:
        from datetime import datetime, timezone
        payload = (goal_id, expected_status, new_status, actor, rationale)
        with self._lock:
            self._connection.execute("BEGIN IMMEDIATE")
            try:
                previous = self._connection.execute(
                    "SELECT * FROM goal_status_audit WHERE operation_id=?",
                    (operation_id,),
                ).fetchone()
                if previous is not None:
                    recorded = (
                        previous["goal_id"], previous["previous_status"],
                        previous["new_status"], previous["actor"], previous["rationale"],
                    )
                    if recorded != payload:
                        raise ValueError("goal transition idempotency conflict")
                    goal = self._connection.execute(
                        "SELECT * FROM goals WHERE goal_id=?", (goal_id,)
                    ).fetchone()
                    if goal is None:
                        raise KeyError(goal_id)
                    self._connection.commit()
                    return self._goal_from_row(goal), False

                current = self._connection.execute(
                    "SELECT status FROM goals WHERE goal_id=?", (goal_id,)
                ).fetchone()
                if current is None:
                    raise KeyError(goal_id)
                if current["status"] != expected_status:
                    raise ValueError("stale goal status")
                now = datetime.now(timezone.utc).isoformat()
                cursor = self._connection.execute(
                    """UPDATE goals SET status=?,updated_at=?,
                       started_at=CASE WHEN ?='active' THEN COALESCE(started_at, ?) ELSE started_at END,
                       finished_at=CASE WHEN ? IN ('completed','cancelled') THEN ? ELSE finished_at END
                       WHERE goal_id=? AND status=?""",
                    (new_status, now, new_status, now, new_status, now,
                     goal_id, expected_status),
                )
                if cursor.rowcount != 1:
                    raise ValueError("stale goal status")
                self._connection.execute(
                    """INSERT INTO goal_status_audit(
                        audit_id,operation_id,goal_id,previous_status,new_status,
                        actor,rationale,occurred_at
                    ) VALUES(?,?,?,?,?,?,?,?)""",
                    (audit_id, operation_id, goal_id, expected_status, new_status,
                     actor, rationale, now),
                )
                goal = self._connection.execute(
                    "SELECT * FROM goals WHERE goal_id=?", (goal_id,)
                ).fetchone()
                self._connection.commit()
                return self._goal_from_row(goal), True
            except Exception:
                self._connection.rollback()
                raise

    def goal_status_audit(self, goal_id: str) -> list[dict[str, Any]]:
        self.get_goal(goal_id)
        with self._lock:
            rows = self._connection.execute(
                "SELECT * FROM goal_status_audit WHERE goal_id=? ORDER BY occurred_at,audit_id",
                (goal_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def assign_task_goal(self, task_id: str, goal_id: str, source: str) -> dict[str, Any]:
        from datetime import datetime, timezone
        now = datetime.now(timezone.utc).isoformat()
        with self._lock, self._connection:
            goal = self._connection.execute(
                "SELECT status FROM goals WHERE goal_id=?", (goal_id,)
            ).fetchone()
            if goal is None:
                raise KeyError(goal_id)
            if goal["status"] in {"completed", "cancelled"}:
                raise ValueError("Cannot assign a task to a terminal goal")
            cursor = self._connection.execute(
                """UPDATE tasks SET goal_id=?,goal_link_source=?,goal_linked_at=?,updated_at=?
                   WHERE task_id=?""",
                (goal_id, source, now, now, task_id),
            )
            if cursor.rowcount != 1:
                raise KeyError(task_id)
            row = self._connection.execute(
                "SELECT * FROM tasks WHERE task_id=?", (task_id,)
            ).fetchone()
        return self._task_from_row(row)

    def unassign_task_goal(self, task_id: str) -> dict[str, Any]:
        from datetime import datetime, timezone
        with self._lock, self._connection:
            cursor = self._connection.execute(
                """UPDATE tasks SET goal_id=NULL,goal_link_source=NULL,
                   goal_linked_at=NULL,updated_at=? WHERE task_id=?""",
                (datetime.now(timezone.utc).isoformat(), task_id),
            )
            if cursor.rowcount != 1:
                raise KeyError(task_id)
            row = self._connection.execute(
                "SELECT * FROM tasks WHERE task_id=?", (task_id,)
            ).fetchone()
        return self._task_from_row(row)

    @staticmethod
    def _task_from_row(row: sqlite3.Row) -> dict[str, Any]:
        item = dict(row)
        item["metadata"] = json.loads(item.pop("metadata_json"))
        return item

    def create_task(self, task_id: str, title: str, description: str, source: str,
                    priority: float, metadata: dict[str, Any]) -> dict[str, Any]:
        from datetime import datetime, timezone
        now = datetime.now(timezone.utc).isoformat()
        with self._lock, self._connection:
            self._connection.execute(
                """INSERT INTO tasks(
                    task_id,title,description,status,priority,source,created_at,updated_at,metadata_json
                ) VALUES(?,?,?,'pending',?,?,?,?,?)""",
                (task_id, title, description, float(priority), source, now, now,
                 json.dumps(metadata, ensure_ascii=False, sort_keys=True)),
            )
            row = self._connection.execute(
                "SELECT * FROM tasks WHERE task_id=?", (task_id,)
            ).fetchone()
        return self._task_from_row(row)

    def get_task(self, task_id: str) -> dict[str, Any]:
        with self._lock:
            row = self._connection.execute(
                "SELECT * FROM tasks WHERE task_id=?", (task_id,)
            ).fetchone()
        if row is None:
            raise KeyError(task_id)
        return self._task_from_row(row)

    def list_tasks(self, status: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        if limit < 1:
            raise ValueError("limit must be positive")
        query = "SELECT * FROM tasks"
        params: tuple[Any, ...] = ()
        if status:
            query += " WHERE status=?"
            params = (status,)
        query += (
            " ORDER BY CASE status WHEN 'active' THEN 0 WHEN 'paused' THEN 1 "
            "WHEN 'pending' THEN 2 ELSE 3 END, priority DESC, updated_at DESC LIMIT ?"
        )
        params += (limit,)
        with self._lock:
            rows = self._connection.execute(query, params).fetchall()
        return [self._task_from_row(row) for row in rows]

    def update_task_status(self, task_id: str, status: str) -> dict[str, Any]:
        from datetime import datetime, timezone
        now = datetime.now(timezone.utc).isoformat()
        with self._lock, self._connection:
            cursor = self._connection.execute(
                """UPDATE tasks SET status=?, updated_at=?,
                   started_at=CASE WHEN ?='active' THEN COALESCE(started_at, ?) ELSE started_at END,
                   finished_at=CASE WHEN ? IN ('completed','cancelled') THEN ? ELSE finished_at END
                   WHERE task_id=?""",
                (status, now, status, now, status, now, task_id),
            )
            if cursor.rowcount != 1:
                raise KeyError(task_id)
            row = self._connection.execute(
                "SELECT * FROM tasks WHERE task_id=?", (task_id,)
            ).fetchone()
        return self._task_from_row(row)

    def create_task_interruption(self, interruption_id: str, task_id: str,
                                 reason: str, source: str) -> dict[str, Any]:
        from datetime import datetime, timezone
        now = datetime.now(timezone.utc).isoformat()
        with self._lock, self._connection:
            task = self._connection.execute(
                "SELECT status FROM tasks WHERE task_id=?", (task_id,)
            ).fetchone()
            if task is None:
                raise KeyError(task_id)
            if task["status"] != "active":
                raise ValueError("Прервать можно только активную задачу")
            open_item = self._connection.execute(
                "SELECT 1 FROM task_interruptions WHERE task_id=? AND status='open' LIMIT 1",
                (task_id,),
            ).fetchone()
            if open_item:
                raise ValueError("У задачи уже есть незакрытое прерывание")
            self._connection.execute(
                """INSERT INTO task_interruptions(
                    interruption_id,task_id,reason,source,status,occurred_at
                ) VALUES(?,?,?,?, 'open', ?)""",
                (interruption_id, task_id, reason, source, now),
            )
            self._connection.execute(
                "UPDATE tasks SET status='paused',updated_at=? WHERE task_id=?",
                (now, task_id),
            )
            row = self._connection.execute(
                "SELECT * FROM task_interruptions WHERE interruption_id=?",
                (interruption_id,),
            ).fetchone()
        return dict(row)

    def resume_task(self, task_id: str) -> tuple[dict[str, Any], dict[str, Any]]:
        from datetime import datetime, timezone
        now = datetime.now(timezone.utc).isoformat()
        with self._lock, self._connection:
            task = self._connection.execute(
                "SELECT status FROM tasks WHERE task_id=?", (task_id,)
            ).fetchone()
            if task is None:
                raise KeyError(task_id)
            if task["status"] != "paused":
                raise ValueError("Возобновить можно только приостановленную задачу")
            interruption = self._connection.execute(
                "SELECT * FROM task_interruptions WHERE task_id=? AND status='open' "
                "ORDER BY occurred_at DESC LIMIT 1", (task_id,),
            ).fetchone()
            if interruption is None:
                raise ValueError("У задачи нет открытого прерывания")
            self._connection.execute(
                "UPDATE task_interruptions SET status='resumed',resolved_at=? WHERE interruption_id=?",
                (now, interruption["interruption_id"]),
            )
            self._connection.execute(
                "UPDATE tasks SET status='active',updated_at=? WHERE task_id=?",
                (now, task_id),
            )
            task_row = self._connection.execute(
                "SELECT * FROM tasks WHERE task_id=?", (task_id,)
            ).fetchone()
            interruption_row = self._connection.execute(
                "SELECT * FROM task_interruptions WHERE interruption_id=?",
                (interruption["interruption_id"],),
            ).fetchone()
        return self._task_from_row(task_row), dict(interruption_row)

    def task_interruptions(self, task_id: str) -> list[dict[str, Any]]:
        self.get_task(task_id)
        with self._lock:
            rows = self._connection.execute(
                "SELECT * FROM task_interruptions WHERE task_id=? ORDER BY occurred_at, interruption_id",
                (task_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def assign_context_task(self, context_id: str, task_id: str | None) -> dict[str, Any]:
        from datetime import datetime, timezone
        with self._lock, self._connection:
            if task_id is not None and self._connection.execute(
                "SELECT 1 FROM tasks WHERE task_id=?", (task_id,)
            ).fetchone() is None:
                raise KeyError(task_id)
            cursor = self._connection.execute(
                "UPDATE working_contexts SET task_id=?,updated_at=? WHERE context_id=?",
                (task_id, datetime.now(timezone.utc).isoformat(), context_id),
            )
            if cursor.rowcount != 1:
                raise KeyError(context_id)
            row = self._connection.execute(
                "SELECT * FROM working_contexts WHERE context_id=?", (context_id,)
            ).fetchone()
        return dict(row)

    def cancel_task(self, task_id: str) -> dict[str, Any]:
        from datetime import datetime, timezone
        now = datetime.now(timezone.utc).isoformat()
        with self._lock, self._connection:
            row = self._connection.execute(
                "SELECT status FROM tasks WHERE task_id=?", (task_id,)
            ).fetchone()
            if row is None:
                raise KeyError(task_id)
            if row["status"] in {"completed", "cancelled"}:
                raise ValueError("Задача уже завершена")
            self._connection.execute(
                "UPDATE task_interruptions SET status='dismissed',resolved_at=? "
                "WHERE task_id=? AND status='open'",
                (now, task_id),
            )
            self._connection.execute(
                "UPDATE tasks SET status='cancelled',updated_at=?,finished_at=? WHERE task_id=?",
                (now, now, task_id),
            )
            task = self._connection.execute(
                "SELECT * FROM tasks WHERE task_id=?", (task_id,)
            ).fetchone()
        return self._task_from_row(task)

    @staticmethod
    def _working_item_from_row(row: sqlite3.Row) -> dict[str, Any]:
        item = dict(row)
        item["focused"] = bool(item["focused"])
        item["metadata"] = json.loads(item.pop("metadata_json"))
        return item

    def create_working_context(self, context_id: str, name: str, capacity: int, source: str) -> dict[str, Any]:
        from datetime import datetime, timezone
        now = datetime.now(timezone.utc).isoformat()
        with self._lock, self._connection:
            self._connection.execute(
                "INSERT INTO working_contexts(context_id,name,status,capacity,source,created_at,updated_at) VALUES(?,?,'active',?,?,?,?)",
                (context_id, name, capacity, source, now, now),
            )
            row = self._connection.execute("SELECT * FROM working_contexts WHERE context_id=?", (context_id,)).fetchone()
        return dict(row)

    def list_working_contexts(self, status: str | None = None) -> list[dict[str, Any]]:
        query = "SELECT * FROM working_contexts"
        params: tuple[Any, ...] = ()
        if status:
            query += " WHERE status=?"; params = (status,)
        query += " ORDER BY CASE status WHEN 'active' THEN 0 WHEN 'paused' THEN 1 ELSE 2 END, updated_at DESC"
        with self._lock:
            return [dict(row) for row in self._connection.execute(query, params).fetchall()]

    def get_working_context(self, context_id: str) -> dict[str, Any]:
        with self._lock:
            row = self._connection.execute("SELECT * FROM working_contexts WHERE context_id=?", (context_id,)).fetchone()
        if row is None: raise KeyError(context_id)
        return dict(row)

    def get_current_working_context(self) -> dict[str, Any] | None:
        with self._lock:
            row = self._connection.execute(
                """SELECT c.* FROM working_memory_state s
                   JOIN working_contexts c ON c.context_id=s.current_context_id
                   WHERE s.singleton_id=1"""
            ).fetchone()
        return dict(row) if row is not None else None

    def select_current_working_context(self, context_id: str | None) -> dict[str, Any] | None:
        with self._lock, self._connection:
            if context_id is not None:
                row = self._connection.execute(
                    "SELECT * FROM working_contexts WHERE context_id=?", (context_id,)
                ).fetchone()
                if row is None:
                    raise KeyError(context_id)
                if row["status"] != "active":
                    raise ValueError("Текущим можно выбрать только активный контекст")
            self._connection.execute(
                "UPDATE working_memory_state SET current_context_id=? WHERE singleton_id=1",
                (context_id,),
            )
            if context_id is None:
                return None
            return dict(self._connection.execute(
                "SELECT * FROM working_contexts WHERE context_id=?", (context_id,)
            ).fetchone())

    def update_working_context_status(self, context_id: str, status: str) -> dict[str, Any]:
        from datetime import datetime, timezone
        with self._lock, self._connection:
            if status != "active":
                self._connection.execute(
                    """UPDATE working_memory_state SET current_context_id=NULL
                       WHERE singleton_id=1 AND current_context_id=?""", (context_id,)
                )
            cursor = self._connection.execute("UPDATE working_contexts SET status=?,updated_at=? WHERE context_id=?",
                (status, datetime.now(timezone.utc).isoformat(), context_id))
            if cursor.rowcount != 1: raise KeyError(context_id)
            row = self._connection.execute("SELECT * FROM working_contexts WHERE context_id=?", (context_id,)).fetchone()
        return dict(row)

    def create_working_item(
        self, item_id: str, context_id: str, item_type: str, content: str,
        source: str, memory_id: str | None, priority: float, metadata: dict[str, Any],
        operation_id: str, event_id: str, occurred_at: str,
    ) -> tuple[dict[str, Any], bool, dict[str, Any]]:
        from neurocore.salience import salience_sort_key

        payload = {
            "context_id": context_id, "item_type": item_type, "content": content,
            "source": source, "memory_id": memory_id, "priority": float(priority),
            "metadata": metadata,
        }
        payload_json = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        with self._lock:
            self._connection.execute("BEGIN IMMEDIATE")
            try:
                previous = self._connection.execute(
                    "SELECT * FROM working_item_add_audit WHERE operation_id=?",
                    (operation_id,),
                ).fetchone()
                if previous is not None:
                    if previous["payload_json"] != payload_json:
                        raise ValueError("working item add idempotency conflict")
                    existing = self._connection.execute(
                        "SELECT * FROM working_items WHERE item_id=?", (previous["item_id"],)
                    ).fetchone()
                    if existing is None:
                        raise RuntimeError("working item add audit references a missing item")
                    self._connection.commit()
                    audit = dict(previous)
                    audit["decision"] = audit["decision"]
                    audit["decision_data"] = json.loads(audit.pop("decision_json"))
                    return self._working_item_from_row(existing), False, audit

                context = self._connection.execute(
                    "SELECT * FROM working_contexts WHERE context_id=?", (context_id,)
                ).fetchone()
                if context is None:
                    raise KeyError(context_id)
                if context["status"] != "active":
                    raise ValueError("Контекст не активен")

                active_count = self._connection.execute(
                    "SELECT COUNT(*) FROM working_items WHERE context_id=? AND status='active'",
                    (context_id,),
                ).fetchone()[0]
                relevance = False
                if context["task_id"] is not None:
                    task = self._connection.execute(
                        "SELECT status,goal_id FROM tasks WHERE task_id=?", (context["task_id"],)
                    ).fetchone()
                    if task is not None:
                        relevance = task["status"] == "active"
                        if not relevance and task["goal_id"] is not None:
                            goal = self._connection.execute(
                                "SELECT status FROM goals WHERE goal_id=?", (task["goal_id"],)
                            ).fetchone()
                            relevance = goal is not None and goal["status"] == "active"

                incoming_factors = {
                    "item_id": item_id, "manual_override": False,
                    "legacy_focus": False, "active_work_relevance": relevance,
                    "priority": float(priority), "updated_at": occurred_at,
                    "created_at": occurred_at, "focus_source": None,
                }
                incoming_key = salience_sort_key(
                    manual_override=False, active_work_relevance=relevance,
                    priority=float(priority), updated_at=occurred_at,
                    created_at=occurred_at, item_id=item_id,
                )
                evicted_item_id = None
                decision = "capacity_available"
                victim_factors = None
                if active_count >= context["capacity"]:
                    candidates = self._connection.execute(
                        """SELECT * FROM working_items
                           WHERE context_id=? AND status='active'""", (context_id,)
                    ).fetchall()
                    eligible = [
                        row for row in candidates
                        if row["focus_source"] not in {"manual", "legacy"}
                    ]
                    if not eligible:
                        raise ValueError("Рабочая память заполнена: нет допустимого элемента для вытеснения")
                    victim = max(
                        eligible,
                        key=lambda row: salience_sort_key(
                            manual_override=False,
                            active_work_relevance=relevance,
                            priority=row["priority"],
                            updated_at=row["updated_at"],
                            created_at=row["created_at"],
                            item_id=row["item_id"],
                        ),
                    )
                    victim_key = salience_sort_key(
                        manual_override=False, active_work_relevance=relevance,
                        priority=victim["priority"], updated_at=victim["updated_at"],
                        created_at=victim["created_at"], item_id=victim["item_id"],
                    )
                    if incoming_key >= victim_key:
                        raise ValueError(
                            "Рабочая память заполнена: входящий элемент не значимее кандидата на вытеснение"
                        )
                    evicted_item_id = victim["item_id"]
                    decision = "capacity_eviction"
                    victim_factors = {
                        "item_id": victim["item_id"],
                        "manual_override": False,
                        "legacy_focus": False,
                        "active_work_relevance": relevance,
                        "priority": float(victim["priority"]),
                        "updated_at": victim["updated_at"],
                        "created_at": victim["created_at"],
                        "focus_source": victim["focus_source"],
                    }

                position = self._connection.execute(
                    "SELECT COALESCE(MAX(position),0)+1 FROM working_items WHERE context_id=?",
                    (context_id,),
                ).fetchone()[0]
                self._connection.execute(
                    """INSERT INTO working_items(
                        item_id,context_id,item_type,content,source,memory_id,priority,focused,status,
                        position,created_at,updated_at,metadata_json,focus_source,
                        evicted_at,eviction_reason,eviction_source,eviction_operation_id
                    ) VALUES(?,?,?,?,?,?,?,0,'active',?,?,?,?,NULL,NULL,NULL,NULL,NULL)""",
                    (
                        item_id, context_id, item_type, content, source, memory_id,
                        float(priority), position, occurred_at, occurred_at,
                        json.dumps(metadata, ensure_ascii=False, sort_keys=True),
                    ),
                )
                decision_data = {
                    "reason": "capacity_eviction" if evicted_item_id else "capacity_available",
                    "incoming": incoming_factors,
                    "victim": victim_factors,
                }
                self._connection.execute(
                    """INSERT INTO working_item_add_audit(
                        operation_id,item_id,context_id,evicted_item_id,source,event_id,
                        payload_json,decision_json,decision,occurred_at
                    ) VALUES(?,?,?,?,?,?,?,?,?,?)""",
                    (
                        operation_id, item_id, context_id, evicted_item_id, source,
                        event_id, payload_json,
                        json.dumps(decision_data, ensure_ascii=False, sort_keys=True),
                        decision, occurred_at,
                    ),
                )
                if evicted_item_id is not None:
                    self._connection.execute(
                        """UPDATE working_items
                           SET status='evicted',focused=0,focus_source=NULL,
                               evicted_at=?,eviction_reason='capacity_eviction',
                               eviction_source=?,eviction_operation_id=?
                           WHERE item_id=? AND status='active'""",
                        (occurred_at, source, operation_id, evicted_item_id),
                    )
                    if self._connection.execute("SELECT changes()").fetchone()[0] != 1:
                        raise RuntimeError("Кандидат на вытеснение изменился во время операции")
                self._connection.execute(
                    "UPDATE working_contexts SET updated_at=? WHERE context_id=?",
                    (occurred_at, context_id),
                )
                row = self._connection.execute(
                    "SELECT * FROM working_items WHERE item_id=?", (item_id,)
                ).fetchone()
                audit_row = self._connection.execute(
                    "SELECT * FROM working_item_add_audit WHERE operation_id=?", (operation_id,)
                ).fetchone()
                self._connection.commit()
                audit = dict(audit_row)
                audit["decision_data"] = json.loads(audit.pop("decision_json"))
                return self._working_item_from_row(row), True, audit
            except Exception:
                self._connection.rollback()
                raise

    def list_working_item_add_audit(
        self, context_id: str | None = None, limit: int = 100
    ) -> list[dict[str, Any]]:
        if not isinstance(limit, int) or limit < 1 or limit > 1000:
            raise ValueError("Лимит должен быть целым числом от 1 до 1000")
        query = "SELECT * FROM working_item_add_audit"
        params: tuple[Any, ...] = ()
        if context_id is not None:
            query += " WHERE context_id=?"
            params = (context_id,)
        query += " ORDER BY occurred_at DESC, operation_id DESC LIMIT ?"
        params += (limit,)
        with self._lock:
            rows = self._connection.execute(query, params).fetchall()
        result = []
        for row in rows:
            item = dict(row)
            item["decision_data"] = json.loads(item.pop("decision_json"))
            result.append(item)
        return result

    def list_working_items(self, context_id: str, status: str | None = None) -> list[dict[str, Any]]:
        self.get_working_context(context_id)
        query = "SELECT * FROM working_items WHERE context_id=?"; params: tuple[Any, ...] = (context_id,)
        if status:
            query += " AND status=?"; params += (status,)
        query += " ORDER BY focused DESC, priority DESC, position ASC"
        with self._lock:
            return [self._working_item_from_row(row) for row in self._connection.execute(query, params).fetchall()]

    def get_working_item(self, item_id: str) -> dict[str, Any]:
        with self._lock:
            row = self._connection.execute("SELECT * FROM working_items WHERE item_id=?", (item_id,)).fetchone()
        if row is None: raise KeyError(item_id)
        return self._working_item_from_row(row)

    def focus_working_item(self, item_id: str) -> dict[str, Any]:
        with self._lock, self._connection:
            row = self._connection.execute("SELECT * FROM working_items WHERE item_id=?", (item_id,)).fetchone()
            if row is None: raise KeyError(item_id)
            context = self._connection.execute("SELECT status FROM working_contexts WHERE context_id=?", (row["context_id"],)).fetchone()
            if row["status"] != "active" or context["status"] != "active":
                raise ValueError("Фокус можно установить только на элемент активного контекста")
            self._connection.execute(
                "UPDATE working_items SET focused=0,focus_source=NULL WHERE context_id=?",
                (row["context_id"],),
            )
            self._connection.execute(
                "UPDATE working_items SET focused=1,focus_source='manual' WHERE item_id=?",
                (item_id,),
            )
            result = self._connection.execute("SELECT * FROM working_items WHERE item_id=?", (item_id,)).fetchone()
        return self._working_item_from_row(result)

    def clear_working_item_focus(self, context_id: str) -> dict[str, Any] | None:
        with self._lock, self._connection:
            row = self._connection.execute(
                "SELECT * FROM working_items WHERE context_id=? AND focused=1", (context_id,)
            ).fetchone()
            if row is None:
                return None
            self._connection.execute(
                "UPDATE working_items SET focused=0,focus_source=NULL WHERE context_id=? AND focused=1",
                (context_id,),
            )
            return self._working_item_from_row(row)

    def apply_attention_decision(
        self, decision_id: str, context_id: str, selected_item_id: str | None,
        decision_source: str, reason: str, candidates_json: str, occurred_at: str,
    ) -> dict[str, Any]:
        if decision_source not in {"explicit_recompute", "state_change"}:
            raise ValueError("Недопустимый источник решения внимания")
        with self._lock, self._connection:
            state = self._connection.execute(
                "SELECT current_context_id FROM working_memory_state WHERE singleton_id=1"
            ).fetchone()
            if state is None or state["current_context_id"] != context_id:
                raise ValueError("AttentionService может работать только с выбранным текущим контекстом")
            context = self._connection.execute(
                "SELECT status FROM working_contexts WHERE context_id=?", (context_id,)
            ).fetchone()
            if context is None:
                raise KeyError(context_id)
            if context["status"] != "active":
                raise ValueError("Текущий контекст больше не активен")
            current = self._connection.execute(
                "SELECT item_id,focus_source FROM working_items WHERE context_id=? AND focused=1",
                (context_id,),
            ).fetchone()
            actual_reason = reason
            if current is not None and current["focus_source"] in {"manual", "legacy"}:
                if selected_item_id != current["item_id"]:
                    selected_item_id = current["item_id"]
                    actual_reason = (
                        "manual_override_preserved"
                        if current["focus_source"] == "manual"
                        else "legacy_focus_protected"
                    )
            else:
                if current is not None and current["item_id"] != selected_item_id:
                    self._connection.execute(
                        "UPDATE working_items SET focused=0,focus_source=NULL WHERE item_id=?",
                        (current["item_id"],),
                    )
                if selected_item_id is not None:
                    candidate = self._connection.execute(
                        """SELECT item_id FROM working_items
                           WHERE item_id=? AND context_id=? AND status='active'""",
                        (selected_item_id, context_id),
                    ).fetchone()
                    if candidate is None:
                        raise ValueError("Выбранный элемент больше не является активным кандидатом")
                    if current is None or current["item_id"] != selected_item_id:
                        self._connection.execute(
                            """UPDATE working_items SET focused=1,focus_source='automatic'
                               WHERE item_id=?""", (selected_item_id,)
                        )
            cursor = self._connection.execute(
                """INSERT INTO attention_decisions(
                       decision_id,context_id,selected_item_id,decision_source,reason,candidates_json,occurred_at
                   ) VALUES(?,?,?,?,?,?,?)""",
                (decision_id, context_id, selected_item_id, decision_source, actual_reason,
                 candidates_json, occurred_at),
            )
            selected = self._connection.execute(
                "SELECT focus_source FROM working_items WHERE item_id=?",
                (selected_item_id,),
            ).fetchone() if selected_item_id else None
            return {
                "decision_id": decision_id,
                "context_id": context_id,
                "selected_item_id": selected_item_id,
                "focus_source": selected["focus_source"] if selected else None,
                "reason": actual_reason,
                "focus_changed": bool(
                    (current["item_id"] if current else None) != selected_item_id
                ),
                "occurred_at": occurred_at,
            }

    def list_attention_decisions(
        self, context_id: str | None = None, limit: int = 100
    ) -> list[dict[str, Any]]:
        if not isinstance(limit, int) or limit < 1 or limit > 1000:
            raise ValueError("Лимит должен быть целым числом от 1 до 1000")
        query = "SELECT * FROM attention_decisions"
        params: tuple[Any, ...] = ()
        if context_id is not None:
            query += " WHERE context_id=?"
            params = (context_id,)
        query += " ORDER BY occurred_at DESC, decision_id DESC LIMIT ?"
        params += (limit,)
        with self._lock:
            rows = self._connection.execute(query, params).fetchall()
        return [
            {**dict(row), "candidates": json.loads(row["candidates_json"])}
            for row in rows
        ]

    def update_working_item_priority(self, item_id: str, priority: float) -> dict[str, Any]:
        from datetime import datetime, timezone
        with self._lock, self._connection:
            cursor = self._connection.execute("UPDATE working_items SET priority=?,updated_at=? WHERE item_id=? AND status='active'",
                (float(priority), datetime.now(timezone.utc).isoformat(), item_id))
            if cursor.rowcount != 1:
                if self._connection.execute("SELECT 1 FROM working_items WHERE item_id=?", (item_id,)).fetchone() is None: raise KeyError(item_id)
                raise ValueError("Нельзя менять приоритет удалённого элемента")
            row = self._connection.execute("SELECT * FROM working_items WHERE item_id=?", (item_id,)).fetchone()
        return self._working_item_from_row(row)

    def remove_working_item(self, item_id: str) -> dict[str, Any]:
        from datetime import datetime, timezone
        with self._lock, self._connection:
            cursor = self._connection.execute("UPDATE working_items SET status='removed',focused=0,focus_source=NULL,updated_at=? WHERE item_id=? AND status='active'",
                (datetime.now(timezone.utc).isoformat(), item_id))
            if cursor.rowcount != 1:
                if self._connection.execute("SELECT 1 FROM working_items WHERE item_id=?", (item_id,)).fetchone() is None: raise KeyError(item_id)
                raise ValueError("Элемент уже освобождён")
            row = self._connection.execute("SELECT * FROM working_items WHERE item_id=?", (item_id,)).fetchone()
        return self._working_item_from_row(row)

    def create_working_route(self, route_id: str, item_id: str, destination_component_id: str,
                             rationale: str, event_id: str) -> dict[str, Any]:
        from datetime import datetime, timezone
        now = datetime.now(timezone.utc).isoformat()
        with self._lock, self._connection:
            self._connection.execute(
                "INSERT INTO working_routes(route_id,item_id,destination_component_id,rationale,event_id,status,created_at) VALUES(?,?,?,?,?,'pending',?)",
                (route_id, item_id, destination_component_id, rationale, event_id, now),
            )
            row = self._connection.execute("SELECT * FROM working_routes WHERE route_id=?", (route_id,)).fetchone()
        return dict(row)

    def update_working_route_status(self, route_id: str, status: str) -> dict[str, Any]:
        if status not in {"emitted", "failed"}:
            raise ValueError("Недопустимый статус маршрута")
        with self._lock, self._connection:
            cursor = self._connection.execute(
                "UPDATE working_routes SET status=? WHERE route_id=? AND status='pending'",
                (status, route_id),
            )
            if cursor.rowcount != 1:
                row = self._connection.execute(
                    "SELECT * FROM working_routes WHERE route_id=?", (route_id,)
                ).fetchone()
                if row is None:
                    raise KeyError(route_id)
                if row["status"] != status:
                    raise ValueError("Статус маршрута уже изменён")
            row = self._connection.execute(
                "SELECT * FROM working_routes WHERE route_id=?", (route_id,)
            ).fetchone()
            return dict(row)

    def working_routes(self, item_id: str | None = None) -> list[dict[str, Any]]:
        query = "SELECT * FROM working_routes"; params: tuple[Any, ...] = ()
        if item_id: query += " WHERE item_id=?"; params = (item_id,)
        query += " ORDER BY created_at DESC"
        with self._lock:
            return [dict(row) for row in self._connection.execute(query, params).fetchall()]

    def list_agent_action_permissions(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._connection.execute(
                "SELECT action_type, enabled, updated_at, actor "
                "FROM agent_action_permissions ORDER BY action_type"
            ).fetchall()
        return [
            {
                "action_type": row["action_type"],
                "enabled": bool(row["enabled"]),
                "updated_at": row["updated_at"],
                "actor": row["actor"],
            }
            for row in rows
        ]

    def set_agent_action_permission(
        self, action_type: str, enabled: bool, actor: str, updated_at: str,
    ) -> None:
        if not isinstance(action_type, str) or not action_type.strip():
            raise ValueError("An action type is required")
        if not isinstance(enabled, bool):
            raise ValueError("Permission enabled flag must be boolean")
        if not isinstance(actor, str) or not actor.strip():
            raise ValueError("Permission actor is required")
        with self._lock:
            self._connection.execute(
                """INSERT INTO agent_action_permissions(action_type, enabled, updated_at, actor)
                   VALUES(?, ?, ?, ?)
                   ON CONFLICT(action_type) DO UPDATE SET
                       enabled=excluded.enabled,
                       updated_at=excluded.updated_at,
                       actor=excluded.actor""",
                (action_type, int(enabled), updated_at, actor),
            )
            self._connection.commit()

    def close(self) -> None:
        with self._lock:
            self._connection.close()
