"""Russian-language desktop explorer for runtime topology and persistent memory."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from uuid import uuid4

from PySide6.QtCore import Qt, QTimer, QDateTime, QEvent
from PySide6.QtWidgets import (
    QApplication, QComboBox, QHBoxLayout, QLabel, QListWidget, QListWidgetItem, QMainWindow,
    QMessageBox, QPlainTextEdit, QSplitter, QTabWidget, QVBoxLayout, QWidget,
    QLineEdit, QPushButton, QFormLayout, QGroupBox, QDateTimeEdit, QCheckBox,
    QSpinBox, QDoubleSpinBox,
)

from neurocore.core.runtime import NeuroCore
from neurocore.visualization.graph_canvas import GraphCanvas
from neurocore.visualization.memory_canvas import MemoryGraphCanvas
from neurocore.visualization.knowledge_canvas import ConceptGraphCanvas
from neurocore.visualization import ru
from neurocore.visualization.tasks_tab import TasksTab
from neurocore.visualization.goals_tab import GoalsTab
from neurocore.visualization.attention_tab import AttentionTab
from neurocore.visualization.cognition_tab import CognitiveCycleTab
from neurocore.visualization.chat_tab import ChronicleChatTab


class MainWindow(QMainWindow):
    def __init__(self, runtime: NeuroCore) -> None:
        super().__init__()
        self.runtime = runtime
        self.graph_canvas = GraphCanvas()
        self.memory_canvas = MemoryGraphCanvas()
        self.knowledge_canvas = ConceptGraphCanvas()
        self.selected_id: str | None = None
        self.selected_memory_ids: set[str] = set()
        self._semantic_scores: dict[str, float] = {}
        self.active_ids: set[str] = set()
        self.active_calls: list[dict] = []
        self._activity_summary: dict[str, dict] = {}
        self.setWindowTitle("NEUROCORE — обозреватель когнитивной системы")
        screen = QApplication.primaryScreen()
        if screen is not None:
            available = screen.availableGeometry()
            width = max(320, min(1500, available.width() - 32))
            height = max(240, min(940, available.height() - 64))
            self.setMinimumSize(min(720, width), min(480, height))
            self.resize(width, height)
            self.move(
                available.x() + max(0, (available.width() - width) // 2),
                available.y() + max(0, (available.height() - height) // 2),
            )
        else:
            self.resize(1200, 800)
        self._build_ui()
        # Real keyboard/mouse interaction resets the heartbeat idle timer.
        for widget in [self, *self.findChildren(QWidget)]:
            widget.installEventFilter(self)
        self.refresh()
        self.refresh_memories()
        self.refresh_concepts()
        self.refresh_candidates()
        self._refresh_semantic_status()
        self._refresh_timer = QTimer(self)
        self._refresh_timer.timeout.connect(self.refresh_activity)
        self._refresh_timer.start(100)

    def _build_ui(self) -> None:
        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_topology_tab(), "Архитектура системы")
        self.tabs.addTab(self._build_memory_tab(), "Память")
        self.tabs.addTab(self._build_knowledge_tab(), "Понятия и знания")
        self.tabs.addTab(self._build_consolidation_tab(), "Консолидация")
        self.tabs.addTab(self._build_working_memory_tab(), "Рабочая память")
        self.attention_tab = AttentionTab(self.runtime)
        self.tabs.addTab(self.attention_tab, "Внимание")
        self.goals_tab = GoalsTab(self.runtime)
        self.tabs.addTab(self.goals_tab, "Цели")
        self.tasks_tab = TasksTab(self.runtime)
        self.tabs.addTab(self.tasks_tab, "Задачи")
        self.cognition_tab = CognitiveCycleTab(self.runtime)
        self.tabs.addTab(self.cognition_tab, "Когнитивный цикл")
        self.chat_tab = ChronicleChatTab(self.runtime)
        self.tabs.addTab(self.chat_tab, "Чат с Хроникой")
        self.setCentralWidget(self.tabs)
        self.setStyleSheet("""
            QMainWindow, QWidget { background: #101827; color: #dce8ff; }
            QListWidget, QPlainTextEdit, QComboBox, QLineEdit { background: #0b1220; border: 1px solid #29364d;
                border-radius: 5px; padding: 5px; color: #dce8ff; }
            QListWidget::item:selected { background: #244b70; }
            QLabel { color: #b8c8e3; }
            QPushButton { background: #244b70; border: 1px solid #42658a; border-radius: 5px; padding: 7px; }
            QPushButton:hover { background: #315d87; }
            QTabBar::tab { background: #172338; padding: 9px 18px; }
            QTabBar::tab:selected { background: #244b70; }
            QGroupBox { border: 1px solid #29364d; border-radius: 6px; margin-top: 8px; padding: 8px; }
            QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 4px; }
        """)

    def _build_topology_tab(self) -> QWidget:
        root = QWidget()
        outer = QVBoxLayout(root)
        header = QHBoxLayout()
        title = QLabel("NEUROCORE")
        title.setStyleSheet("font-size: 22px; font-weight: 700; color: #dce8ff;")
        subtitle = QLabel("Текущая структура системы · WASD: сдвиг · стрелки: поворот · Q/E: высота · мышь: вращение · колесо: масштаб")
        subtitle.setStyleSheet("color: #91a4c4;")
        header.addWidget(title); header.addSpacing(18); header.addWidget(subtitle); header.addStretch(1)
        self.area_filter = QComboBox()
        self.area_filter.addItem("Все области", None)
        self.area_filter.currentIndexChanged.connect(self.refresh)
        header.addWidget(QLabel("Область:")); header.addWidget(self.area_filter)
        outer.addLayout(header)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(self.graph_canvas.widget)
        right = QWidget(); right_layout = QVBoxLayout(right)
        right_layout.addWidget(QLabel("ЗАРЕГИСТРИРОВАННЫЕ КОМПОНЕНТЫ"))
        self.component_list = QListWidget()
        self.component_list.currentItemChanged.connect(self._selection_changed)
        right_layout.addWidget(self.component_list, 3)
        right_layout.addWidget(QLabel("СВЕДЕНИЯ О КОМПОНЕНТЕ"))
        self.details = QPlainTextEdit(); self.details.setReadOnly(True); self.details.setMaximumBlockCount(1000)
        right_layout.addWidget(self.details, 2)
        right_layout.addWidget(QLabel("ЖУРНАЛ СОБЫТИЙ В РЕАЛЬНОМ ВРЕМЕНИ"))
        self.event_log = QPlainTextEdit(); self.event_log.setReadOnly(True); self.event_log.setMaximumBlockCount(300)
        right_layout.addWidget(self.event_log, 2)
        splitter.addWidget(right); splitter.setSizes([1000, 400]); outer.addWidget(splitter)
        return root

    def _build_memory_tab(self) -> QWidget:
        root = QWidget(); outer = QVBoxLayout(root)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        left = QWidget(); left_layout = QVBoxLayout(left)
        create_group = QGroupBox("Новая запись памяти")
        form = QFormLayout(create_group)
        self.memory_type = QComboBox()
        self.memory_type.addItem("Эпизодическая", "episodic")
        self.memory_type.addItem("Семантическая", "semantic")
        self.memory_content = QPlainTextEdit(); self.memory_content.setPlaceholderText("Содержание воспоминания или факта…")
        self.memory_content.setMaximumHeight(100)
        self.memory_tags = QLineEdit(); self.memory_tags.setPlaceholderText("тег1, тег2, тег3")
        self.memory_created_at = QDateTimeEdit(QDateTime.currentDateTimeUtc())
        self.memory_created_at.setDisplayFormat("dd.MM.yyyy HH:mm:ss")
        self.memory_created_at.setCalendarPopup(True)
        self.memory_has_date = QCheckBox("Указать дату события / факта")
        self.memory_created_at.setEnabled(False)
        self.memory_has_date.toggled.connect(self.memory_created_at.setEnabled)
        date_row = QWidget(); date_layout = QHBoxLayout(date_row); date_layout.setContentsMargins(0, 0, 0, 0)
        date_layout.addWidget(self.memory_has_date); date_layout.addWidget(self.memory_created_at)
        form.addRow("Тип:", self.memory_type); form.addRow("Содержание:", self.memory_content)
        form.addRow("Дата:", date_row); form.addRow("Теги:", self.memory_tags)
        self.add_memory_button = QPushButton("Сохранить запись")
        self.add_memory_button.clicked.connect(self._create_memory)
        form.addRow(self.add_memory_button)
        left_layout.addWidget(create_group)

        search_row = QHBoxLayout()
        self.memory_search = QLineEdit(); self.memory_search.setPlaceholderText("Поиск по тексту и тегам…")
        self.memory_search.textChanged.connect(self.refresh_memories)
        self.memory_filter = QComboBox()
        self.memory_filter.addItem("Все типы", None)
        self.memory_filter.addItem("Эпизодические", "episodic")
        self.memory_filter.addItem("Семантические", "semantic")
        self.memory_filter.currentIndexChanged.connect(self.refresh_memories)
        search_row.addWidget(self.memory_search, 3); search_row.addWidget(self.memory_filter, 1)
        left_layout.addLayout(search_row)
        semantic_row = QHBoxLayout()
        self.semantic_search_button = QPushButton("Найти по смыслу")
        self.semantic_search_button.clicked.connect(self._run_semantic_search)
        self.semantic_index_button = QPushButton("Обновить векторный индекс")
        self.semantic_index_button.clicked.connect(self._rebuild_semantic_index)
        semantic_row.addWidget(self.semantic_search_button)
        semantic_row.addWidget(self.semantic_index_button)
        left_layout.addLayout(semantic_row)
        self.semantic_status = QLabel("Семантический индекс ещё не проверен.")
        self.semantic_status.setWordWrap(True)
        left_layout.addWidget(self.semantic_status)
        self.memory_list = QListWidget(); self.memory_list.setSelectionMode(QListWidget.SelectionMode.ExtendedSelection)
        self.memory_list.itemSelectionChanged.connect(self._memory_selection_changed)
        left_layout.addWidget(QLabel("СОХРАНЁННЫЕ ЗАПИСИ")); left_layout.addWidget(self.memory_list, 1)
        memory_actions = QHBoxLayout()
        self.edit_memory_button = QPushButton("Редактировать выбранную")
        self.edit_memory_button.clicked.connect(self._edit_memory)
        self.archive_memory_button = QPushButton("В архив")
        self.archive_memory_button.clicked.connect(self._archive_memory)
        self.memory_audit_button = QPushButton("История изменений")
        self.memory_audit_button.clicked.connect(self._show_memory_audit)
        memory_actions.addWidget(self.edit_memory_button)
        memory_actions.addWidget(self.memory_audit_button)
        memory_actions.addWidget(self.archive_memory_button)
        left_layout.addLayout(memory_actions)

        link_group = QGroupBox("Явная ассоциация между двумя выбранными записями")
        link_form = QFormLayout(link_group)
        self.link_type = QComboBox()
        for label, kind in (
            ("Связано с", "related_to"), ("Подтверждает", "supports"),
            ("Противоречит", "contradicts"), ("Вызывает", "causes"),
            ("Предшествует", "precedes"), ("Получено из", "derived_from"),
        ):
            self.link_type.addItem(label, kind)
        self.link_rationale = QLineEdit(); self.link_rationale.setPlaceholderText("Почему эти записи связаны?")
        self.link_button = QPushButton("Создать типизированную связь для двух выбранных записей")
        self.link_button.clicked.connect(self._create_memory_link)
        link_form.addRow("Тип связи:", self.link_type); link_form.addRow("Основание:", self.link_rationale)
        link_form.addRow(self.link_button)
        self.reclassify_link_combo = QComboBox()
        self.reclassify_kind = QComboBox()
        for label, kind in (
            ("Связано с", "related_to"), ("Подтверждает", "supports"),
            ("Противоречит", "contradicts"), ("Вызывает", "causes"),
            ("Предшествует", "precedes"), ("Получено из", "derived_from"),
        ):
            self.reclassify_kind.addItem(label, kind)
        self.reclassify_rationale = QLineEdit()
        self.reclassify_rationale.setPlaceholderText("Основание новой классификации")
        self.reclassify_button = QPushButton("Переклассифицировать выбранную связь")
        self.reclassify_button.clicked.connect(self._reclassify_selected_link)
        link_form.addRow("Существующая связь:", self.reclassify_link_combo)
        link_form.addRow("Новый тип:", self.reclassify_kind)
        link_form.addRow("Основание:", self.reclassify_rationale)
        link_form.addRow(self.reclassify_button)
        self.usage_rationale = QLineEdit()
        self.usage_rationale.setPlaceholderText("Почему подтверждаешь использование этой связи?")
        self.confirm_link_usage_button = QPushButton("Подтвердить использование выбранной связи")
        self.confirm_link_usage_button.clicked.connect(self._confirm_association_use)
        link_form.addRow("Подтверждение использования:", self.usage_rationale)
        link_form.addRow(self.confirm_link_usage_button)
        left_layout.addWidget(link_group)

        right = QWidget(); right_layout = QVBoxLayout(right)
        right_layout.addWidget(QLabel("ГРАФ РЕАЛЬНЫХ ВОСПОМИНАНИЙ"))
        right_layout.addWidget(self.memory_canvas.widget, 3)
        right_layout.addWidget(QLabel("СВЕДЕНИЯ О ВЫБРАННОЙ ЗАПИСИ"))
        self.memory_details = QPlainTextEdit(); self.memory_details.setReadOnly(True)
        right_layout.addWidget(self.memory_details, 2)
        splitter.addWidget(left); splitter.addWidget(right); splitter.setSizes([600, 900])
        outer.addWidget(splitter)
        return root

    def _build_consolidation_tab(self) -> QWidget:
        root = QWidget(); outer = QVBoxLayout(root)
        intro = QLabel(
            "Кандидаты создаются только из существующих семантических воспоминаний. "
            "Текст не переписывается и не считается истинным автоматически. Каждый результат сохраняет источник."
        )
        intro.setWordWrap(True); outer.addWidget(intro)
        actions = QHBoxLayout()
        self.extract_candidates_button = QPushButton("Извлечь кандидаты из памяти")
        self.extract_candidates_button.clicked.connect(self._extract_candidates)
        self.analyze_candidates_button = QPushButton("Найти повторы и возможные противоречия")
        self.analyze_candidates_button.clicked.connect(self._analyze_candidates)
        self.candidate_filter = QComboBox()
        self.candidate_filter.addItem("Все статусы", None)
        self.candidate_filter.addItem("Ожидают проверки", "pending")
        self.candidate_filter.addItem("Приняты", "accepted")
        self.candidate_filter.addItem("Отклонены", "rejected")
        self.candidate_filter.addItem("Отложены", "deferred")
        self.candidate_filter.currentIndexChanged.connect(self.refresh_candidates)
        self.candidate_status = QLabel("Кандидаты ещё не извлекались.")
        actions.addWidget(self.extract_candidates_button); actions.addWidget(self.analyze_candidates_button)
        actions.addWidget(self.candidate_filter); actions.addWidget(self.candidate_status, 1)
        outer.addLayout(actions)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        self.candidate_list = QListWidget()
        self.candidate_list.currentItemChanged.connect(self._candidate_selection_changed)
        splitter.addWidget(self.candidate_list)
        right = QWidget(); layout = QVBoxLayout(right)
        layout.addWidget(QLabel("ТЕКСТ КАНДИДАТА И ЕГО ПРОИСХОЖДЕНИЕ"))
        self.candidate_details = QPlainTextEdit(); self.candidate_details.setReadOnly(True)
        layout.addWidget(self.candidate_details, 1)
        review = QHBoxLayout()
        self.candidate_accept_button = QPushButton("Принять")
        self.candidate_reject_button = QPushButton("Отклонить")
        self.candidate_defer_button = QPushButton("Отложить")
        self.candidate_accept_button.clicked.connect(lambda: self._review_candidate("accepted"))
        self.candidate_reject_button.clicked.connect(lambda: self._review_candidate("rejected"))
        self.candidate_defer_button.clicked.connect(lambda: self._review_candidate("deferred"))
        review.addWidget(self.candidate_accept_button); review.addWidget(self.candidate_reject_button); review.addWidget(self.candidate_defer_button)
        layout.addLayout(review); splitter.addWidget(right); splitter.setSizes([500, 900]); outer.addWidget(splitter)
        return root

    def refresh_candidates(self, *_args, selected_id: str | None = None) -> None:
        status = self.candidate_filter.currentData()
        candidates = self.runtime.consolidation.list_candidates(status)
        self.candidate_list.blockSignals(True); self.candidate_list.clear()
        for candidate in candidates:
            preview = candidate["candidate_text"].replace("\n", " ")
            if len(preview) > 85: preview = preview[:82] + "…"
            row = QListWidgetItem(f"[{candidate['status']}] {preview}")
            row.setData(Qt.ItemDataRole.UserRole, candidate["candidate_id"])
            self.candidate_list.addItem(row)
            if candidate["candidate_id"] == selected_id:
                self.candidate_list.setCurrentItem(row)
        self.candidate_list.blockSignals(False)
        self.candidate_status.setText(f"Кандидатов: {len(candidates)}")
        self._candidate_selection_changed()

    def _selected_candidate_id(self) -> str | None:
        item = self.candidate_list.currentItem()
        return item.data(Qt.ItemDataRole.UserRole) if item else None

    def _candidate_selection_changed(self, *_args) -> None:
        candidate_id = self._selected_candidate_id()
        if not candidate_id:
            self.candidate_details.clear()
            for button in (self.candidate_accept_button, self.candidate_reject_button, self.candidate_defer_button):
                button.setEnabled(False)
            return
        candidate = next((item for item in self.runtime.consolidation.list_candidates()
                          if item["candidate_id"] == candidate_id), None)
        if not candidate: return
        evidence_lines = []
        for evidence in candidate["evidence"]:
            evidence_lines.append(
                f"• ID памяти: {evidence['memory_id']}\n  Тип: {evidence['memory_type']}\n"
                f"  Источник: {evidence['memory_source']}\n  Текст источника: {evidence['source_snapshot']}\n"
                f"  Архивирована: {'да' if evidence['deleted_at'] else 'нет'}"
            )
        related = self.runtime.consolidation.relations(candidate_id)
        relation_lines = []
        for relation in related:
            other_id = relation["target_candidate_id"] if relation["source_candidate_id"] == candidate_id else relation["source_candidate_id"]
            other = next((value for value in self.runtime.consolidation.list_candidates()
                          if value["candidate_id"] == other_id), None)
            other_text = other["candidate_text"] if other else "Источник больше недоступен"
            relation_lines.append(f"• {relation['relation_type']} · сходство {relation['similarity']:.3f}\n  {relation['rationale']}\n  Другая запись: {other_text}")
        self.candidate_details.setPlainText(
            f"Статус: {candidate['status']}\nТип: {candidate['candidate_type']}\n\n"
            f"Текст (дословно из памяти):\n{candidate['candidate_text']}\n\n"
            f"Примечание: {candidate['rationale']}\n\nИСТОЧНИКИ:\n" + "\n\n".join(evidence_lines) +
            "\n\nВОЗМОЖНЫЕ СВЯЗИ (эвристика, не утверждение):\n" + ("\n\n".join(relation_lines) if relation_lines else "Не обнаружены.")
        )
        pending = candidate["status"] == "pending"
        for button in (self.candidate_accept_button, self.candidate_reject_button, self.candidate_defer_button):
            button.setEnabled(pending)

    def _extract_candidates(self) -> None:
        try:
            result = self.runtime.consolidation.extract_candidates()
            self.refresh_candidates()
            QMessageBox.information(self, "Извлечение завершено",
                f"Создано кандидатов: {result['created']}\nДобавлено дополнительных источников: {result['evidence_added']}\n\n"
                "Тексты перенесены дословно из семантической памяти. Они не стали фактами автоматически.")
        except Exception as exc:
            QMessageBox.warning(self, "Не удалось извлечь кандидатов", str(exc))

    def _analyze_candidates(self) -> None:
        try:
            result = self.runtime.consolidation.analyze_candidates()
            self._candidate_selection_changed()
            QMessageBox.information(self, "Анализ завершён",
                f"Возможных повторов: {result['possible_duplicates']}\n"
                f"Возможных противоречий: {result['possible_conflicts']}\n\n"
                "Это лексические подсказки для проверки, а не установленные факты.")
        except Exception as exc:
            QMessageBox.warning(self, "Не удалось выполнить анализ", str(exc))

    def _review_candidate(self, decision: str) -> None:
        candidate_id = self._selected_candidate_id()
        if not candidate_id: return
        try:
            self.runtime.consolidation.review(candidate_id, decision)
            self.refresh_candidates(selected_id=candidate_id)
        except Exception as exc:
            QMessageBox.warning(self, "Не удалось сохранить решение", str(exc))

    def _build_working_memory_tab(self) -> QWidget:
        root = QWidget(); outer = QVBoxLayout(root)
        intro = QLabel(
            "Рабочая память удерживает данные текущей задачи отдельно от долговременной памяти. "
            "Элементы ограничены вместимостью контекста; освобождение не удаляет исходные воспоминания. "
            "Маршрутизация фиксирует отправленное событие, но сама по себе не означает, что подсистема его обработала."
        )
        intro.setWordWrap(True); outer.addWidget(intro)
        splitter = QSplitter(Qt.Orientation.Horizontal)

        left = QWidget(); left_layout = QVBoxLayout(left)
        context_group = QGroupBox("Контексты текущей работы")
        context_form = QFormLayout(context_group)
        self.working_context_name = QLineEdit(); self.working_context_name.setPlaceholderText("Например: текущая задача")
        self.working_context_capacity = QSpinBox(); self.working_context_capacity.setRange(1, 500); self.working_context_capacity.setValue(12)
        self.working_context_create = QPushButton("Создать контекст")
        self.working_context_create.clicked.connect(self._create_working_context)
        context_form.addRow("Название:", self.working_context_name)
        context_form.addRow("Вместимость:", self.working_context_capacity)
        context_form.addRow(self.working_context_create)
        left_layout.addWidget(context_group)
        self.working_context_list = QListWidget()
        self.working_context_list.currentItemChanged.connect(self._working_context_changed)
        left_layout.addWidget(QLabel("СОХРАНЁННЫЕ КОНТЕКСТЫ")); left_layout.addWidget(self.working_context_list, 1)
        self.working_current_context_status = QLabel()
        self.working_current_context_status.setWordWrap(True)
        left_layout.addWidget(self.working_current_context_status)
        context_actions = QHBoxLayout()
        self.working_context_select_current = QPushButton("Установить текущим")
        self.working_context_select_current.clicked.connect(self._select_current_working_context)
        self.working_context_pause = QPushButton("Пауза / продолжить")
        self.working_context_pause.clicked.connect(self._toggle_working_context)
        self.working_context_close = QPushButton("Закрыть контекст")
        self.working_context_close.clicked.connect(self._close_working_context)
        context_actions.addWidget(self.working_context_select_current)
        context_actions.addWidget(self.working_context_pause); context_actions.addWidget(self.working_context_close)
        left_layout.addLayout(context_actions)

        add_group = QGroupBox("Добавить в рабочий контекст")
        add_form = QFormLayout(add_group)
        self.working_text = QPlainTextEdit(); self.working_text.setPlaceholderText("Текст, который нужно удерживать в текущей задаче…")
        self.working_text.setMaximumHeight(90)
        self.working_priority = QDoubleSpinBox(); self.working_priority.setRange(0.0, 1.0); self.working_priority.setSingleStep(0.05); self.working_priority.setValue(0.5)
        self.working_add_text = QPushButton("Добавить текст")
        self.working_add_text.clicked.connect(self._add_working_text)
        self.working_memory_ref = QComboBox()
        self.working_add_ref = QPushButton("Добавить ссылку на выбранное воспоминание")
        self.working_add_ref.clicked.connect(self._add_working_memory_reference)
        add_form.addRow("Текст:", self.working_text); add_form.addRow("Приоритет (0–1):", self.working_priority)
        add_form.addRow(self.working_add_text); add_form.addRow("Долговременная память:", self.working_memory_ref); add_form.addRow(self.working_add_ref)
        left_layout.addWidget(add_group)

        right = QWidget(); right_layout = QVBoxLayout(right)
        right_layout.addWidget(QLabel("АКТИВНЫЕ ЭЛЕМЕНТЫ РАБОЧЕЙ ПАМЯТИ"))
        self.working_item_list = QListWidget()
        self.working_item_list.currentItemChanged.connect(self._working_item_changed)
        right_layout.addWidget(self.working_item_list, 2)
        item_actions = QHBoxLayout()
        self.working_focus_button = QPushButton("Установить фокус")
        self.working_focus_button.clicked.connect(self._focus_working_item)
        self.working_remove_button = QPushButton("Освободить элемент")
        self.working_remove_button.clicked.connect(self._remove_working_item)
        item_actions.addWidget(self.working_focus_button); item_actions.addWidget(self.working_remove_button)
        right_layout.addLayout(item_actions)
        route_group = QGroupBox("Маршрутизация")
        route_form = QFormLayout(route_group)
        self.working_route_target = QComboBox()
        self.working_route_reason = QLineEdit(); self.working_route_reason.setPlaceholderText("Почему направляем информацию сюда?")
        self.working_route_button = QPushButton("Отправить событие подсистеме")
        self.working_route_button.clicked.connect(self._route_working_item)
        route_form.addRow("Реальный компонент:", self.working_route_target)
        route_form.addRow("Основание:", self.working_route_reason); route_form.addRow(self.working_route_button)
        right_layout.addWidget(route_group)
        self.working_item_details = QPlainTextEdit(); self.working_item_details.setReadOnly(True)
        right_layout.addWidget(QLabel("СВЕДЕНИЯ И ИСТОРИЯ МАРШРУТИЗАЦИИ")); right_layout.addWidget(self.working_item_details, 2)
        splitter.addWidget(left); splitter.addWidget(right); splitter.setSizes([650, 850]); outer.addWidget(splitter)
        self._refresh_working_memory_sources()
        self.refresh_working_memory()
        return root

    def _refresh_working_memory_sources(self) -> None:
        current = self.working_memory_ref.currentData() if hasattr(self, "working_memory_ref") else None
        self.working_memory_ref.blockSignals(True); self.working_memory_ref.clear()
        for memory in self.runtime.memory.list(limit=100000):
            label = f"[{ 'Эпизодическая' if memory.memory_type == 'episodic' else 'Семантическая' }] {memory.content[:90]}"
            self.working_memory_ref.addItem(label, memory.memory_id)
        if current:
            index = self.working_memory_ref.findData(current)
            if index >= 0: self.working_memory_ref.setCurrentIndex(index)
        self.working_memory_ref.blockSignals(False)
        self.working_route_target.clear()
        for component in self.runtime.registry.all():
            if component.component_id != "working_memory.service":
                self.working_route_target.addItem(f"{component.name} · {component.component_id}", component.component_id)

    def refresh_working_memory(self, *_args, selected_context: str | None = None) -> None:
        previous = selected_context or (self.working_context_list.currentItem().data(Qt.ItemDataRole.UserRole) if self.working_context_list.currentItem() else None)
        self.working_context_list.blockSignals(True); self.working_context_list.clear(); selected = None
        current_context = self.runtime.working_memory.get_current_context()
        current_context_id = current_context.context_id if current_context else None
        for context in self.runtime.working_memory.list_contexts():
            active_count = len(self.runtime.working_memory.list_items(context.context_id, "active"))
            status_label = {"active": "активен", "paused": "пауза", "closed": "закрыт"}.get(context.status, context.status)
            current_marker = " · ТЕКУЩИЙ" if context.context_id == current_context_id else ""
            row = QListWidgetItem(f"[{status_label}] {context.name} · {active_count}/{context.capacity}{current_marker}")
            row.setData(Qt.ItemDataRole.UserRole, context.context_id); self.working_context_list.addItem(row)
            if context.context_id == previous: selected = row
        if selected: self.working_context_list.setCurrentItem(selected)
        elif self.working_context_list.count(): self.working_context_list.setCurrentRow(0)
        self.working_context_list.blockSignals(False)
        self._working_context_changed()

    def _select_current_working_context(self) -> None:
        context_id = self._selected_working_context()
        if not context_id:
            return
        try:
            context = self.runtime.working_memory.select_current_context(
                context_id, "user:desktop_interface",
            )
            self.refresh_working_memory(selected_context=context.context_id)
        except Exception as exc:
            QMessageBox.warning(self, "Не удалось выбрать текущий контекст", str(exc))

    def _selected_working_context(self) -> str | None:
        row = self.working_context_list.currentItem()
        return row.data(Qt.ItemDataRole.UserRole) if row else None

    def _selected_working_item(self) -> str | None:
        row = self.working_item_list.currentItem()
        return row.data(Qt.ItemDataRole.UserRole) if row else None

    def _working_context_changed(self, *_args) -> None:
        context_id = self._selected_working_context()
        self.working_item_list.clear()
        current_context = self.runtime.working_memory.get_current_context()
        current_context_id = current_context.context_id if current_context else None
        if not context_id:
            self.working_item_details.clear()
            self.working_current_context_status.setText(
                f"Текущий контекст: {current_context.name}" if current_context else "Текущий контекст не выбран."
            )
            self.working_context_select_current.setEnabled(False)
            self.working_context_pause.setEnabled(False); self.working_context_close.setEnabled(False)
            self.working_add_text.setEnabled(False); self.working_add_ref.setEnabled(False)
            return
        context = self.runtime.working_memory.get_context(context_id)
        is_current = context.context_id == current_context_id
        self.working_current_context_status.setText(
            f"Текущий контекст: {current_context.name}" if current_context else "Текущий контекст не выбран."
        )
        self.working_context_select_current.setText("Уже текущий" if is_current else "Установить текущим")
        self.working_context_select_current.setEnabled(context.status == "active" and not is_current)
        self.working_context_pause.setText("Продолжить" if context.status == "paused" else "Пауза")
        self.working_context_pause.setEnabled(context.status != "closed")
        self.working_context_close.setEnabled(context.status != "closed")
        self.working_add_text.setEnabled(context.status == "active")
        self.working_add_ref.setEnabled(context.status == "active")
        for item in self.runtime.working_memory.list_items(context_id):
            prefix = "★ " if item.focused else ""
            label = f"{prefix}[{item.status}] [{item.priority:.2f}] {item.content.replace(chr(10), ' ')[:100]}"
            row = QListWidgetItem(label); row.setData(Qt.ItemDataRole.UserRole, item.item_id); self.working_item_list.addItem(row)
        self._working_item_changed()

    def _working_item_changed(self, *_args) -> None:
        item_id = self._selected_working_item()
        context_id = self._selected_working_context()
        context_active = bool(context_id and self.runtime.working_memory.get_context(context_id).status == "active")
        if not item_id:
            self.working_focus_button.setEnabled(False)
            self.working_remove_button.setEnabled(False)
            self.working_route_button.setEnabled(False)
            self.working_item_details.clear()
            return
        item = self.runtime.working_memory.get_item(item_id)
        active_item = item.status == "active"
        self.working_focus_button.setEnabled(active_item and context_active)
        self.working_remove_button.setEnabled(active_item)
        self.working_route_button.setEnabled(active_item and context_active)
        routes = self.runtime.working_memory.routes(item_id)
        route_lines = [f"• {r['destination_component_id']} · событие отправлено · {r['created_at']}\n  Основание: {r['rationale']}" for r in routes]
        self.working_item_details.setPlainText(
            f"Тип: {item.item_type}\nСтатус: {item.status}\nПриоритет: {item.priority:.2f}\n"
            f"Фокус: {'да' if item.focused else 'нет'} ({item.focus_source or 'нет'})\nИсточник: {item.source}\n"
            f"ID долговременной памяти: {item.memory_id or 'нет'}\n"
            f"Вытеснен: {item.evicted_at or 'нет'}\nПричина: {item.eviction_reason or 'нет'}\n"
            f"Источник вытеснения: {item.eviction_source or 'нет'}\n"
            f"Операция вытеснения: {item.eviction_operation_id or 'нет'}\n\n"
            f"Текст / снимок на момент добавления:\n{item.content}\n\n"
            "МАРШРУТИЗАЦИЯ (событие отправлено; обработка не подтверждена):\n" + ("\n".join(route_lines) or "Запросов пока нет.")
        )

    def _create_working_context(self) -> None:
        try:
            context = self.runtime.working_memory.create_context(self.working_context_name.text(), "user:desktop_interface", self.working_context_capacity.value())
            self.working_context_name.clear(); self.refresh_working_memory(selected_context=context.context_id)
        except Exception as exc: QMessageBox.warning(self, "Не удалось создать контекст", str(exc))

    def _toggle_working_context(self) -> None:
        context_id = self._selected_working_context()
        if not context_id: return
        try:
            context = self.runtime.working_memory.get_context(context_id)
            status = "active" if context.status == "paused" else "paused"
            self.runtime.working_memory.set_context_status(context_id, status); self.refresh_working_memory(selected_context=context_id)
        except Exception as exc: QMessageBox.warning(self, "Не удалось изменить контекст", str(exc))

    def _close_working_context(self) -> None:
        context_id = self._selected_working_context()
        if not context_id: return
        try:
            self.runtime.working_memory.set_context_status(context_id, "closed"); self.refresh_working_memory(selected_context=context_id)
        except Exception as exc: QMessageBox.warning(self, "Не удалось закрыть контекст", str(exc))

    def _add_working_text(self) -> None:
        context_id = self._selected_working_context()
        if not context_id: QMessageBox.information(self, "Выберите контекст", "Сначала создай или выбери контекст."); return
        try:
            item = self.runtime.working_memory.add_text(context_id, self.working_text.toPlainText(), "user:desktop_interface", self.working_priority.value())
            self.working_text.clear(); self.refresh_working_memory(selected_context=context_id)
            for i in range(self.working_item_list.count()):
                row = self.working_item_list.item(i)
                if row.data(Qt.ItemDataRole.UserRole) == item.item_id: self.working_item_list.setCurrentItem(row); break
        except Exception as exc: QMessageBox.warning(self, "Не удалось добавить элемент", str(exc))

    def _add_working_memory_reference(self) -> None:
        context_id, memory_id = self._selected_working_context(), self.working_memory_ref.currentData()
        if not context_id or not memory_id: QMessageBox.information(self, "Недостаточно данных", "Выбери контекст и существующее воспоминание."); return
        try:
            item = self.runtime.working_memory.add_memory_reference(context_id, memory_id, self.working_priority.value())
            self.refresh_working_memory(selected_context=context_id)
            for i in range(self.working_item_list.count()):
                row = self.working_item_list.item(i)
                if row.data(Qt.ItemDataRole.UserRole) == item.item_id: self.working_item_list.setCurrentItem(row); break
        except Exception as exc: QMessageBox.warning(self, "Не удалось добавить воспоминание", str(exc))

    def _focus_working_item(self) -> None:
        item_id = self._selected_working_item(); context_id = self._selected_working_context()
        if not item_id: return
        try: self.runtime.working_memory.focus(item_id); self.refresh_working_memory(selected_context=context_id)
        except Exception as exc: QMessageBox.warning(self, "Не удалось установить фокус", str(exc))

    def _remove_working_item(self) -> None:
        item_id = self._selected_working_item(); context_id = self._selected_working_context()
        if not item_id: return
        try: self.runtime.working_memory.remove_item(item_id); self.refresh_working_memory(selected_context=context_id)
        except Exception as exc: QMessageBox.warning(self, "Не удалось освободить элемент", str(exc))

    def _route_working_item(self) -> None:
        item_id = self._selected_working_item(); context_id = self._selected_working_context()
        destination = self.working_route_target.currentData()
        if not item_id or not destination: return
        try:
            self.runtime.working_memory.route_item(item_id, destination, self.working_route_reason.text())
            self.working_route_reason.clear(); self._working_item_changed()
            QMessageBox.information(self, "Событие отправлено", "Запрос маршрутизации сохранён и опубликован в шине событий. Это не подтверждает обработку целевой подсистемой.")
        except Exception as exc: QMessageBox.warning(self, "Не удалось маршрутизировать элемент", str(exc))

    def _build_knowledge_tab(self) -> QWidget:
        root = QWidget(); outer = QVBoxLayout(root)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        left = QWidget(); left_layout = QVBoxLayout(left)

        create_group = QGroupBox("Новое понятие")
        create_form = QFormLayout(create_group)
        self.concept_name = QLineEdit(); self.concept_name.setPlaceholderText("Например: RTX 5060")
        self.concept_description = QPlainTextEdit(); self.concept_description.setMaximumHeight(75)
        self.create_concept_button = QPushButton("Зарегистрировать понятие")
        self.create_concept_button.clicked.connect(self._create_concept)
        create_form.addRow("Название:", self.concept_name)
        create_form.addRow("Описание:", self.concept_description)
        create_form.addRow(self.create_concept_button)
        left_layout.addWidget(create_group)

        self.concept_search = QLineEdit(); self.concept_search.setPlaceholderText("Поиск понятия или псевдонима…")
        self.concept_search.textChanged.connect(self.refresh_concepts)
        left_layout.addWidget(self.concept_search)
        self.concept_list = QListWidget()
        self.concept_list.currentItemChanged.connect(self._concept_selection_changed)
        left_layout.addWidget(QLabel("ЗАРЕГИСТРИРОВАННЫЕ ПОНЯТИЯ"))
        left_layout.addWidget(self.concept_list, 1)

        alias_group = QGroupBox("Добавить вариант названия выбранного понятия")
        alias_form = QFormLayout(alias_group)
        self.alias_name = QLineEdit(); self.alias_name.setPlaceholderText("Сокращение или альтернативное название")
        self.alias_rationale = QLineEdit(); self.alias_rationale.setPlaceholderText("Почему это название относится к понятию?")
        self.add_alias_button = QPushButton("Добавить псевдоним")
        self.add_alias_button.clicked.connect(self._add_concept_alias)
        alias_form.addRow("Вариант:", self.alias_name)
        alias_form.addRow("Основание:", self.alias_rationale)
        alias_form.addRow(self.add_alias_button)
        left_layout.addWidget(alias_group)

        right = QWidget(); right_layout = QVBoxLayout(right)
        right_layout.addWidget(QLabel("ГРАФ ЗАРЕГИСТРИРОВАННЫХ ПОНЯТИЙ И ЯВНЫХ ОТНОШЕНИЙ"))
        right_layout.addWidget(self.knowledge_canvas.widget, 3)
        right_layout.addWidget(QLabel("КАРТОЧКА ПОНЯТИЯ И ЕГО РЕАЛЬНЫЕ СВЯЗИ"))
        self.concept_details = QPlainTextEdit(); self.concept_details.setReadOnly(True)
        right_layout.addWidget(self.concept_details, 2)

        relation_group = QGroupBox("Типизированное отношение между понятиями")
        relation_form = QFormLayout(relation_group)
        self.relation_target = QComboBox()
        self.relation_type = QComboBox()
        for label, value in (("является разновидностью", "is_a"), ("является экземпляром", "instance_of"),
                             ("является частью", "part_of"), ("связано с", "related_to"),
                             ("вызывает", "causes"), ("предшествует", "precedes"),
                             ("подтверждает", "supports"), ("противоречит", "contradicts")):
            self.relation_type.addItem(label, value)
        self.relation_rationale = QLineEdit(); self.relation_rationale.setPlaceholderText("Обоснование отношения")
        self.create_relation_button = QPushButton("Создать отношение")
        self.create_relation_button.clicked.connect(self._create_concept_relation)
        relation_form.addRow("Целевое понятие:", self.relation_target)
        relation_form.addRow("Тип:", self.relation_type)
        relation_form.addRow("Основание:", self.relation_rationale)
        relation_form.addRow(self.create_relation_button)
        right_layout.addWidget(relation_group)

        attach_group = QGroupBox("Связать существующее воспоминание с понятием")
        attach_form = QFormLayout(attach_group)
        self.concept_memory = QComboBox()
        self.concept_memory_relation = QComboBox()
        for label, value in (("упоминает", "mentions"), ("описывает", "describes"),
                             ("служит подтверждением", "evidence_for"), ("противоречит", "contradicts")):
            self.concept_memory_relation.addItem(label, value)
        self.concept_memory_rationale = QLineEdit(); self.concept_memory_rationale.setPlaceholderText("Основание связи")
        self.link_concept_memory_button = QPushButton("Связать воспоминание с выбранным понятием")
        self.link_concept_memory_button.clicked.connect(self._link_memory_to_concept)
        attach_form.addRow("Воспоминание:", self.concept_memory)
        attach_form.addRow("Тип отношения:", self.concept_memory_relation)
        attach_form.addRow("Основание:", self.concept_memory_rationale)
        attach_form.addRow(self.link_concept_memory_button)
        right_layout.addWidget(attach_group)

        splitter.addWidget(left); splitter.addWidget(right); splitter.setSizes([520, 900])
        outer.addWidget(splitter)
        return root

    def refresh_concepts(self, *_args, select_id: str | None = None) -> None:
        concepts = self.runtime.knowledge.list_concepts(self.concept_search.text().strip())
        self.concept_list.blockSignals(True); self.concept_list.clear(); selected = None
        for concept in concepts:
            row = QListWidgetItem(concept.canonical_name)
            row.setData(Qt.ItemDataRole.UserRole, concept.concept_id)
            self.concept_list.addItem(row)
            if concept.concept_id == select_id:
                selected = row
        if selected is not None:
            selected.setSelected(True); self.concept_list.setCurrentItem(selected)
        elif self.concept_list.count():
            self.concept_list.setCurrentRow(0)
        self.concept_list.blockSignals(False)
        self._refresh_knowledge_combos()
        self._concept_selection_changed()

    def _refresh_knowledge_combos(self) -> None:
        concepts = self.runtime.knowledge.list_concepts(limit=10000)
        current_target = self.relation_target.currentData()
        self.relation_target.blockSignals(True); self.relation_target.clear()
        for concept in concepts:
            self.relation_target.addItem(concept.canonical_name, concept.concept_id)
        if current_target:
            index = self.relation_target.findData(current_target)
            if index >= 0: self.relation_target.setCurrentIndex(index)
        self.relation_target.blockSignals(False)
        memories = self.runtime.memory.list(limit=10000)
        current_memory = self.concept_memory.currentData()
        self.concept_memory.blockSignals(True); self.concept_memory.clear()
        for memory in memories:
            preview = memory.content.replace("\n", " ")
            if len(preview) > 65: preview = preview[:62] + "…"
            self.concept_memory.addItem(preview, memory.memory_id)
        if current_memory:
            index = self.concept_memory.findData(current_memory)
            if index >= 0: self.concept_memory.setCurrentIndex(index)
        self.concept_memory.blockSignals(False)

    def _selected_concept_id(self) -> str | None:
        row = self.concept_list.currentItem()
        return row.data(Qt.ItemDataRole.UserRole) if row else None

    def _concept_selection_changed(self, *_args) -> None:
        concept_id = self._selected_concept_id()
        self.knowledge_canvas.set_graph(self.runtime.knowledge_graph.snapshot(), concept_id)
        if not concept_id:
            self.concept_details.setPlainText("Понятия пока не зарегистрированы. Создай первое реальное понятие.")
            return
        concept = self.runtime.knowledge.get_concept(concept_id)
        relation_lines = []
        for relation in self.runtime.knowledge.relations(concept_id):
            source = self.runtime.knowledge.get_concept(relation.source_concept_id).canonical_name
            target = self.runtime.knowledge.get_concept(relation.target_concept_id).canonical_name
            relation_lines.append(f"{source} —{relation.relation_type}→ {target}\n  Основание: {relation.rationale}\n  Источник: {relation.source}")
        memory_lines = []
        for link in self.runtime.knowledge.memory_links(concept_id):
            try: memory = self.runtime.memory.get(link.memory_id)
            except KeyError: memory = None
            label = memory.content.replace("\n", " ") if memory else f"Архивная запись {link.memory_id}"
            memory_lines.append(f"{link.relation_type}: {label}\n  Основание: {link.rationale}\n  Источник: {link.source}")
        self.concept_details.setPlainText(
            f"Название: {concept.canonical_name}\nID: {concept.concept_id}\nОписание: {concept.description or 'не задано'}\n"
            f"Источник: {concept.source}\nСоздано: {concept.created_at}\n"
            f"Псевдонимы: {', '.join(concept.aliases) or 'нет'}\n\n"
            f"Связанные воспоминания ({len(memory_lines)}):\n" + ("\n".join(memory_lines) or "нет") +
            "\n\nОтношения с понятиями:\n" + ("\n".join(relation_lines) or "нет")
        )

    def _create_concept(self) -> None:
        try:
            concept = self.runtime.knowledge.create_concept(
                self.concept_name.text(), source="user:desktop_interface",
                description=self.concept_description.toPlainText(),
            )
        except Exception as exc:
            QMessageBox.warning(self, "Не удалось зарегистрировать понятие", str(exc)); return
        self.concept_name.clear(); self.concept_description.clear()
        self.concept_search.clear(); self.refresh_concepts(select_id=concept.concept_id)

    def _add_concept_alias(self) -> None:
        concept_id = self._selected_concept_id()
        if not concept_id:
            QMessageBox.information(self, "Выберите понятие", "Сначала выберите понятие."); return
        try:
            self.runtime.knowledge.add_alias(
                concept_id, self.alias_name.text(), self.alias_rationale.text(), "user:desktop_interface",
            )
        except Exception as exc:
            QMessageBox.warning(self, "Не удалось добавить псевдоним", str(exc)); return
        self.alias_name.clear(); self.alias_rationale.clear(); self._concept_selection_changed()

    def _create_concept_relation(self) -> None:
        source_id, target_id = self._selected_concept_id(), self.relation_target.currentData()
        if not source_id or not target_id:
            QMessageBox.information(self, "Недостаточно данных", "Выберите исходное и целевое понятия."); return
        try:
            self.runtime.knowledge.relate(
                source_id, target_id, self.relation_type.currentData(), self.relation_rationale.text(),
                "user:desktop_interface",
            )
        except Exception as exc:
            QMessageBox.warning(self, "Не удалось создать отношение", str(exc)); return
        self.relation_rationale.clear(); self._concept_selection_changed()

    def _link_memory_to_concept(self) -> None:
        concept_id, memory_id = self._selected_concept_id(), self.concept_memory.currentData()
        if not concept_id or not memory_id:
            QMessageBox.information(self, "Недостаточно данных", "Нужно выбрать понятие и существующее воспоминание."); return
        try:
            self.runtime.knowledge.link_memory(
                memory_id, concept_id, self.concept_memory_relation.currentData(),
                self.concept_memory_rationale.text(), "user:desktop_interface",
            )
        except Exception as exc:
            QMessageBox.warning(self, "Не удалось связать воспоминание", str(exc)); return
        self.concept_memory_rationale.clear(); self._concept_selection_changed()

    def refresh(self, *_args) -> None:
        current_area = self.area_filter.currentData()
        current_areas = [self.area_filter.itemData(i) for i in range(self.area_filter.count())]
        desired_areas = [None, *self.runtime.registry.areas()]
        if current_areas != desired_areas:
            self.area_filter.blockSignals(True); self.area_filter.clear()
            self.area_filter.addItem("Все области", None)
            for item in self.runtime.registry.areas(): self.area_filter.addItem(ru.area(item), item)
            self.area_filter.blockSignals(False); current_area = self.area_filter.currentData()
        snapshot = self.runtime.graph.snapshot(current_area)
        previous = self.selected_id
        self.component_list.blockSignals(True); self.component_list.clear(); selected_item = None
        for node in snapshot.nodes:
            item = QListWidgetItem(f"{ru.component_name(node.name)}  ·  {node.component_id}")
            item.setData(Qt.ItemDataRole.UserRole, node.component_id); self.component_list.addItem(item)
            if node.component_id == previous: selected_item = item
        if selected_item: self.component_list.setCurrentItem(selected_item)
        elif self.component_list.count(): self.component_list.setCurrentRow(0)
        self.component_list.blockSignals(False)
        if self.selected_id not in {node.component_id for node in snapshot.nodes}:
            self.selected_id = snapshot.nodes[0].component_id if snapshot.nodes else None
        self.graph_canvas.set_graph(snapshot, self.selected_id, self.active_ids, self.active_calls)
        self._show_details(self.selected_id); self.refresh_activity()

    def _selection_changed(self, current: QListWidgetItem | None, _previous: QListWidgetItem | None) -> None:
        if current is None: return
        component_id = current.data(Qt.ItemDataRole.UserRole)
        if component_id != self.selected_id:
            self.selected_id = component_id; self.runtime.record_selection(component_id)
            self._show_details(component_id)
            self.graph_canvas.set_graph(self.runtime.graph.snapshot(self.area_filter.currentData()), self.selected_id, self.active_ids, self.active_calls)
            self.refresh_activity()

    def _show_details(self, component_id: str | None) -> None:
        if not component_id:
            self.details.setPlainText("В этой области нет зарегистрированных компонентов."); return
        item = self.runtime.registry.get(component_id)
        dependencies = "\n".join(
            f"  • {ru.component_name(self.runtime.registry.get(dep).name)} ({dep})" for dep in item.dependencies
        ) or "  Нет"
        activity = self._activity_summary.get(component_id, {})
        recent_lines = activity.get("recent", [])
        activity_text = (
            f"\n\nРЕАЛЬНЫЕ ОБРАЩЕНИЯ КОМПОНЕНТА\n"
            f"Состояние активности: {'активен' if component_id in self.active_ids else 'ожидает'}\n"
            f"Вызовы в последних событиях: исходящие {activity.get('outgoing', 0)} · входящие {activity.get('incoming', 0)}\n"
            + ("\n".join(f"  • {line}" for line in recent_lines) if recent_lines else "  Пока нет зарегистрированных межкомпонентных вызовов.")
        )
        self.details.setPlainText(
            f"Название: {ru.component_name(item.name)}\nID: {item.component_id}\nОбласть: {ru.area(item.area)}\n"
            f"Тип: {ru.component_type(item.component_type)}\nСтатус: {ru.status(item.status)}\n\n"
            f"Описание:\n{ru.description(item.description)}\n\nОбъявленные зависимости:\n{dependencies}"
            + activity_text
        )

    @staticmethod
    def _event_time(value: str) -> datetime | None:
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
            return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)
        except (TypeError, ValueError):
            return None

    def refresh_activity(self) -> None:
        self.chat_tab.refresh_connection_state()
        events = self.runtime.store.recent_events(200)
        starts: dict[str, dict] = {}
        finishes: dict[str, dict] = {}
        for event in reversed(events):
            data = event.get("data") or {}
            if not isinstance(data, dict):
                continue
            call_id = data.get("call_id")
            if not call_id:
                continue
            if event["event_type"] == "component.call_started":
                starts[call_id] = event
            elif event["event_type"] == "component.call_finished":
                finishes[call_id] = event

        now = datetime.now(timezone.utc)
        self.active_calls = []
        self.active_ids = set()
        summaries: dict[str, dict] = {}
        for call_id, started in starts.items():
            data = started.get("data") or {}
            source_id = started.get("source_id")
            target_id = data.get("target_component_id")
            if not source_id or not target_id:
                continue
            finished = finishes.get(call_id)
            start_time = self._event_time(started.get("occurred_at"))
            finish_time = self._event_time(finished.get("occurred_at")) if finished else None
            if finished and finish_time:
                age = max(0.0, (now - finish_time).total_seconds())
                status = (finished.get("data") or {}).get("status", "completed")
                phase = min(1.0, age / 0.45)
            else:
                age = max(0.0, (now - start_time).total_seconds()) if start_time else 0.0
                phase = (age / 0.55) % 1.0
                status = "running"

            # Counts describe the complete recent-event sample, not just currently animated calls.
            for component_id, direction in ((source_id, "outgoing"), (target_id, "incoming")):
                entry = summaries.setdefault(component_id, {"outgoing": 0, "incoming": 0, "recent": []})
                entry[direction] += 1
                entry["recent"].append(
                    f"{direction}: {source_id} → {target_id} · {data.get('operation', 'call')} · {status}"
                )

            if finished and age > 0.65:
                continue
            self.active_calls.append({
                "source_id": source_id,
                "target_component_id": target_id,
                "phase": phase,
                "status": status,
            })
            self.active_ids.update((source_id, target_id))
        for entry in summaries.values():
            entry["recent"] = entry["recent"][-8:][::-1]
        self._activity_summary = summaries

        lines = []
        for event in reversed(events[:80]):
            timestamp = event["occurred_at"].replace("T", " ")[:19]
            lines.append(f"{timestamp}  [{ru.event_type(event['event_type'])}]  "
                         f"{ru.event_message(event['event_type'], event['message'])}")
        self.event_log.setPlainText("\n".join(lines))
        self.graph_canvas.set_graph(
            self.runtime.graph.snapshot(self.area_filter.currentData()),
            self.selected_id, self.active_ids, self.active_calls,
        )
        if self.selected_id:
            self._show_details(self.selected_id)

    def _create_memory(self) -> None:
        try:
            tags = [part.strip() for part in self.memory_tags.text().split(",") if part.strip()]
            item = self.runtime.memory.create(
                self.memory_type.currentData(), self.memory_content.toPlainText(),
                source="user:desktop_interface", tags=tags,
                metadata={}, event_date=(self.memory_created_at.dateTime().toUTC().toString(Qt.DateFormat.ISODateWithMs)
                                       if self.memory_has_date.isChecked() else None),
            )
        except Exception as exc:
            QMessageBox.warning(self, "Не удалось сохранить память", str(exc)); return
        self.memory_content.clear(); self.memory_tags.clear()
        self.memory_created_at.setDateTime(QDateTime.currentDateTimeUtc())
        self.memory_has_date.setChecked(False)
        self.memory_search.clear(); self.refresh_memories(select_id=item.memory_id)
        self._refresh_knowledge_combos()
        self._refresh_semantic_status()

    def _refresh_semantic_status(self) -> None:
        status = self.runtime.semantic_memory.status()
        self.semantic_status.setText(
            f"Модель: {status['model_name']} · Векторов: {status['current_vectors']}/"
            f"{status['active_memories']} · Ожидают индексации: {status['pending_vectors']}"
        )

    def _rebuild_semantic_index(self) -> None:
        self.semantic_index_button.setEnabled(False)
        self.semantic_search_button.setEnabled(False)
        self.semantic_status.setText("Обновление индекса… При первом запуске может потребоваться загрузка модели.")
        try:
            count = self.runtime.semantic_memory.index_pending()
            self._refresh_semantic_status()
            QMessageBox.information(self, "Семантический индекс", f"Добавлено или обновлено векторов: {count}")
        except Exception as exc:
            QMessageBox.warning(self, "Не удалось обновить индекс", str(exc))
            self._refresh_semantic_status()
        finally:
            self.semantic_index_button.setEnabled(True)
            self.semantic_search_button.setEnabled(True)

    def _run_semantic_search(self) -> None:
        query = self.memory_search.text().strip()
        if not query:
            QMessageBox.information(self, "Нужен запрос", "Введи фразу для семантического поиска.")
            return
        self.semantic_index_button.setEnabled(False)
        self.semantic_search_button.setEnabled(False)
        self.semantic_status.setText("Поиск по смыслу… При первом запуске может потребоваться загрузка модели.")
        try:
            results = self.runtime.semantic_memory.search(query, limit=100)
            selected_type = self.memory_filter.currentData()
            if selected_type:
                results = [item for item in results if item.memory.memory_type == selected_type]
            self._semantic_scores = {item.memory.memory_id: item.score for item in results}
            self.memory_list.blockSignals(True); self.memory_list.clear()
            for result in results:
                memory = result.memory
                preview = memory.content.replace("\n", " ")
                if len(preview) > 76: preview = preview[:73] + "…"
                row = QListWidgetItem(f"{result.score:.3f} · [{ru.memory_type(memory.memory_type)}] {preview}")
                row.setData(Qt.ItemDataRole.UserRole, memory.memory_id)
                self.memory_list.addItem(row)
            self.memory_list.blockSignals(False)
            self._memory_selection_changed()
            self._refresh_semantic_status()
            if not results:
                self.memory_details.setPlainText("Семантический поиск не нашёл подходящих активных записей.")
        except Exception as exc:
            QMessageBox.warning(self, "Семантический поиск недоступен", str(exc))
            self._refresh_semantic_status()
        finally:
            self.semantic_index_button.setEnabled(True)
            self.semantic_search_button.setEnabled(True)

    def refresh_memories(self, *_args, select_id: str | None = None) -> None:
        self._semantic_scores = {}
        query = self.memory_search.text().strip()
        memory_type = self.memory_filter.currentData()
        items = self.runtime.memory.search(query, memory_type) if query else self.runtime.memory.list(memory_type)
        self.memory_list.blockSignals(True); self.memory_list.clear()
        for item in items:
            preview = item.content.replace("\n", " ")
            if len(preview) > 90: preview = preview[:87] + "…"
            row = QListWidgetItem(f"[{ru.memory_type(item.memory_type)}] {preview}")
            row.setData(Qt.ItemDataRole.UserRole, item.memory_id)
            self.memory_list.addItem(row)
            if item.memory_id == select_id: row.setSelected(True)
        self.memory_list.blockSignals(False)
        self._memory_selection_changed()

    def _memory_selection_changed(self) -> None:
        selected = self.memory_list.selectedItems()
        self.selected_memory_ids = {item.data(Qt.ItemDataRole.UserRole) for item in selected}
        if len(selected) == 1:
            memory = self.runtime.memory.get(next(iter(self.selected_memory_ids)))
            links = self.runtime.memory.links(memory.memory_id)
            self.reclassify_link_combo.blockSignals(True)
            self.reclassify_link_combo.clear()
            for link in links:
                self.reclassify_link_combo.addItem(
                    f"{ru.association_kind(link.relation_kind)} · использовано: {link.confirmed_use_count} · {link.link_id[:8]}",
                    link.link_id,
                )
            self.reclassify_link_combo.blockSignals(False)
            self.reclassify_button.setEnabled(bool(links))
            self.confirm_link_usage_button.setEnabled(bool(links))
            link_lines = [
                f"Тип: {ru.association_kind(link.relation_kind)} · исходная строка: {link.relation_type!r}\n"
                f"Основание: {link.rationale} (источник: {link.source})\n"
                f"Подтверждённое использование: {link.confirmed_use_count}; "
                f"последнее: {link.last_confirmed_use_at or 'нет'}"
                for link in links
            ]
            semantic_score = self._semantic_scores.get(memory.memory_id)
            score_line = f"\nСемантическая близость: {semantic_score:.4f}" if semantic_score is not None else ""
            self.memory_details.setPlainText(
                f"ID: {memory.memory_id}\nТип: {ru.memory_type(memory.memory_type)}{score_line}\nДата события: {memory.event_date or 'не указана'}\nСоздано в системе: {memory.created_at}\n"
                f"Источник: {memory.source}\nТеги: {', '.join(memory.tags) or 'нет'}\n\n"
                f"Содержание:\n{memory.content}\n\nСвязи:\n" + ("\n".join(link_lines) if link_lines else "Пока нет связей.")
            )
        elif len(selected) > 1:
            self.reclassify_link_combo.clear()
            self.reclassify_button.setEnabled(False)
            self.confirm_link_usage_button.setEnabled(False)
            self.memory_details.setPlainText(f"Выбрано записей: {len(selected)}. Для создания ассоциации выберите ровно две.")
        else:
            self.reclassify_link_combo.clear()
            self.reclassify_button.setEnabled(False)
            self.confirm_link_usage_button.setEnabled(False)
            self.memory_details.setPlainText("Выберите запись памяти, чтобы посмотреть её свойства.")
        self.memory_canvas.set_graph(self.runtime.memory_graph.snapshot(), self.selected_memory_ids)

    def _edit_memory(self) -> None:
        if len(self.selected_memory_ids) != 1:
            QMessageBox.information(self, "Выберите одну запись", "Для редактирования выберите ровно одну запись.")
            return
        memory_id = next(iter(self.selected_memory_ids))
        memory = self.runtime.memory.get(memory_id)
        from PySide6.QtWidgets import QDialog, QDialogButtonBox
        editor = QDialog(self); editor.setWindowTitle("Редактировать воспоминание")
        layout = QVBoxLayout(editor); form = QFormLayout()
        kind = QComboBox(); kind.addItem("Эпизодическая", "episodic"); kind.addItem("Семантическая", "semantic")
        kind.setCurrentIndex(max(0, kind.findData(memory.memory_type)))
        content = QPlainTextEdit(); content.setPlainText(memory.content)
        tags = QLineEdit(", ".join(memory.tags))
        initial_date = memory.event_date or QDateTime.currentDateTimeUtc().toString(Qt.DateFormat.ISODateWithMs)
        date = QDateTimeEdit(QDateTime.fromString(initial_date.replace("Z", "+00:00"), Qt.DateFormat.ISODateWithMs))
        if not date.dateTime().isValid():
            date.setDateTime(QDateTime.fromString(initial_date, Qt.DateFormat.ISODate))
        date.setDisplayFormat("dd.MM.yyyy HH:mm:ss"); date.setCalendarPopup(True)
        has_date = QCheckBox("Дата известна")
        has_date.setChecked(memory.event_date is not None)
        date.setEnabled(has_date.isChecked()); has_date.toggled.connect(date.setEnabled)
        date_row = QWidget(); date_layout = QHBoxLayout(date_row); date_layout.setContentsMargins(0, 0, 0, 0)
        date_layout.addWidget(has_date); date_layout.addWidget(date)
        form.addRow("Тип:", kind); form.addRow("Содержание:", content)
        form.addRow("Дата события:", date_row); form.addRow("Теги:", tags)
        layout.addLayout(form)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(editor.accept); buttons.rejected.connect(editor.reject); layout.addWidget(buttons)
        editor.resize(560, 420)
        if editor.exec() != QDialog.DialogCode.Accepted:
            return
        try:
            self.runtime.memory.update(
                memory_id, kind.currentData(), content.toPlainText(), memory.source,
                tags=[part.strip() for part in tags.text().split(",") if part.strip()],
                metadata=memory.metadata,
                event_date=(date.dateTime().toUTC().toString(Qt.DateFormat.ISODateWithMs)
                            if has_date.isChecked() else None),
            )
        except Exception as exc:
            QMessageBox.warning(self, "Не удалось изменить запись", str(exc)); return
        self.refresh_memories(select_id=memory_id)
        self._refresh_semantic_status()

    def _show_memory_audit(self) -> None:
        if len(self.selected_memory_ids) != 1:
            QMessageBox.information(self, "Выберите одну запись", "Выберите одну запись, чтобы посмотреть её историю.")
            return
        memory_id = next(iter(self.selected_memory_ids))
        entries = self.runtime.memory.audit(memory_id)
        from PySide6.QtWidgets import QDialog
        dialog = QDialog(self); dialog.setWindowTitle("История изменений записи")
        layout = QVBoxLayout(dialog)
        view = QPlainTextEdit(); view.setReadOnly(True)
        if not entries:
            view.setPlainText("Для этой записи пока нет изменений.")
        else:
            lines = []
            for entry in entries:
                lines.append(
                    f"{entry['occurred_at']} · {entry['action']} · автор: {entry['actor']}"
                )
                if entry["before"] is not None:
                    lines.append("До изменения:\n" + json.dumps(entry["before"], ensure_ascii=False, indent=2))
                if entry["after"] is not None:
                    lines.append("После изменения:\n" + json.dumps(entry["after"], ensure_ascii=False, indent=2))
                lines.append("—" * 48)
            view.setPlainText("\n".join(lines))
        layout.addWidget(view)
        dialog.resize(760, 600)
        dialog.exec()

    def _archive_memory(self) -> None:
        if len(self.selected_memory_ids) != 1:
            QMessageBox.information(self, "Выберите одну запись", "Для архивации выберите ровно одну запись.")
            return
        memory_id = next(iter(self.selected_memory_ids))
        answer = QMessageBox.question(
            self, "Переместить в архив?",
            "Запись исчезнет из активного списка и графа памяти. История и ассоциации сохранятся в базе. Продолжить?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        try:
            self.runtime.memory.archive(memory_id)
        except Exception as exc:
            QMessageBox.warning(self, "Не удалось архивировать запись", str(exc)); return
        self.refresh_memories()
        self._refresh_knowledge_combos()
        self._refresh_semantic_status()

    def _create_memory_link(self) -> None:
        selected = list(self.selected_memory_ids)
        if len(selected) != 2:
            QMessageBox.information(self, "Нужны две записи", "Выберите ровно две записи памяти."); return
        try:
            self.runtime.memory.associate(
                selected[0], selected[1], self.link_type.currentData(), self.link_rationale.text(),
                source="user:desktop_interface",
            )
        except Exception as exc:
            QMessageBox.warning(self, "Не удалось создать связь", str(exc)); return
        self.link_rationale.clear(); self.refresh_memories()

    def _confirm_association_use(self) -> None:
        link_id = self.reclassify_link_combo.currentData()
        rationale = self.usage_rationale.text().strip()
        if not link_id:
            QMessageBox.information(self, "Нет выбранной связи", "Выберите существующую связь.")
            return
        if not rationale:
            QMessageBox.information(self, "Нужно основание", "Опишите, почему подтверждаешь использование.")
            return
        try:
            self.runtime.memory.confirm_association_use(
                link_id=link_id,
                actor="user:desktop_interface",
                rationale=rationale,
                operation_id=str(uuid4()),
            )
        except Exception as exc:
            QMessageBox.warning(self, "Не удалось подтвердить использование", str(exc))
            return
        self.usage_rationale.clear()
        if self.selected_memory_ids:
            self.refresh_memories(select_id=next(iter(self.selected_memory_ids)))

    def _reclassify_selected_link(self) -> None:
        link_id = self.reclassify_link_combo.currentData()
        if not link_id:
            QMessageBox.information(self, "Нет выбранной связи", "Выберите существующую связь."); return
        link = next((item for item in self.runtime.memory.links() if item.link_id == link_id), None)
        if link is None:
            QMessageBox.warning(self, "Связь недоступна", "Обновите список связей и повторите действие."); return
        rationale = self.reclassify_rationale.text().strip()
        if not rationale:
            QMessageBox.information(self, "Нужно основание", "Укажите, почему меняется классификация."); return
        answer = QMessageBox.question(
            self, "Подтвердить направление связи",
            "Переклассификация сохранит исходные source_id и target_id без перестановки. "
            "Подтверждаешь, что это направление соответствует выбранному типу?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        try:
            self.runtime.memory.reclassify_association(
                link_id=link.link_id,
                relation_kind=self.reclassify_kind.currentData(),
                expected_relation_kind=link.relation_kind,
                rationale=rationale,
                source="user:desktop_interface",
                operation_id=str(uuid4()),
                direction_confirmed=True,
            )
        except Exception as exc:
            QMessageBox.warning(self, "Не удалось переклассифицировать связь", str(exc)); return
        self.reclassify_rationale.clear()
        self.refresh_memories(select_id=next(iter(self.selected_memory_ids)))

    def eventFilter(self, watched, event):  # noqa: N802 - Qt API name
        if event.type() in {
            QEvent.Type.MouseButtonPress,
            QEvent.Type.MouseButtonDblClick,
            QEvent.Type.KeyPress,
            QEvent.Type.Wheel,
            QEvent.Type.TouchBegin,
            QEvent.Type.TabletPress,
        }:
            self.runtime.heartbeat.notify_activity()
        return super().eventFilter(watched, event)

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt API name
        try:
            if not self.cognition_tab.shutdown():
                QMessageBox.warning(
                    self,
                    "NEUROCORE ещё выполняет операцию",
                    "Подключение или запрос к Ollama ещё выполняется. Дождись завершения операции и повтори закрытие.",
                )
                event.ignore()
                return
            if not self.chat_tab.shutdown():
                QMessageBox.warning(
                    self,
                    "Хроника ещё отвечает",
                    "Дождись завершения отмены запроса в чате и повтори закрытие окна.",
                )
                event.ignore()
                return
            self._refresh_timer.stop()
            self.runtime.close()
        except Exception as exc:
            QMessageBox.warning(self, "Ошибка завершения NEUROCORE", str(exc))
            event.ignore()
            return
        event.accept()
