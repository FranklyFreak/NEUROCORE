"""Goal tree UI backed exclusively by persisted GoalService records."""
from __future__ import annotations

import json
from uuid import uuid4

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox, QFormLayout, QGroupBox, QHBoxLayout, QLabel, QLineEdit,
    QMessageBox, QPlainTextEdit, QPushButton, QSplitter, QTreeWidget,
    QTreeWidgetItem, QVBoxLayout, QWidget,
)

from neurocore.core.runtime import NeuroCore


class GoalsTab(QWidget):
    def __init__(self, runtime: NeuroCore) -> None:
        super().__init__()
        self.runtime = runtime
        self.selected_goal_id: str | None = None
        self._build_ui()
        self.refresh()

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        intro = QLabel(
            "Цели описывают явно заданные направления работы и могут образовывать иерархию. "
            "Исполнение конкретных задач и история их прерываний остаются в разделе «Задачи»."
        )
        intro.setWordWrap(True)
        outer.addWidget(intro)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        left = QWidget()
        left_layout = QVBoxLayout(left)

        create_group = QGroupBox("Создать цель")
        form = QFormLayout(create_group)
        self.title_input = QLineEdit()
        self.title_input.setPlaceholderText("Название цели")
        self.description_input = QPlainTextEdit()
        self.description_input.setPlaceholderText("Описание")
        self.description_input.setMaximumHeight(70)
        self.outcome_input = QPlainTextEdit()
        self.outcome_input.setPlaceholderText("Желаемый результат")
        self.outcome_input.setMaximumHeight(70)
        self.source_input = QLineEdit("user:desktop_interface")
        self.parent_combo = QComboBox()
        self.create_button = QPushButton("Создать цель")
        self.create_button.clicked.connect(self._create_goal)
        form.addRow("Название:", self.title_input)
        form.addRow("Описание:", self.description_input)
        form.addRow("Результат:", self.outcome_input)
        form.addRow("Источник:", self.source_input)
        form.addRow("Родитель:", self.parent_combo)
        form.addRow(self.create_button)
        left_layout.addWidget(create_group)

        self.goal_tree = QTreeWidget()
        self.goal_tree.setHeaderLabels(["Цель", "Статус"])
        self.goal_tree.currentItemChanged.connect(self._selection_changed)
        left_layout.addWidget(self.goal_tree, 1)
        splitter.addWidget(left)

        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.addWidget(QLabel("СВЕДЕНИЯ О ЦЕЛИ"))
        self.details = QPlainTextEdit()
        self.details.setReadOnly(True)
        right_layout.addWidget(self.details, 1)

        actions = QHBoxLayout()
        self.activate_button = QPushButton("Активировать")
        self.pause_button = QPushButton("Пауза")
        self.resume_button = QPushButton("Возобновить")
        self.complete_button = QPushButton("Завершить")
        self.cancel_button = QPushButton("Отменить")
        for button in (
            self.activate_button, self.pause_button, self.resume_button,
            self.complete_button, self.cancel_button,
        ):
            actions.addWidget(button)
        self.activate_button.clicked.connect(self._activate)
        self.pause_button.clicked.connect(self._pause)
        self.resume_button.clicked.connect(self._resume)
        self.complete_button.clicked.connect(self._complete)
        self.cancel_button.clicked.connect(self._cancel)
        right_layout.addLayout(actions)
        splitter.addWidget(right)
        splitter.setSizes([620, 900])
        outer.addWidget(splitter)

    def refresh(self, *_args) -> None:
        selected_id = self.selected_goal_id
        goals = self.runtime.goals.list_goals(limit=1000)
        by_id = {goal.goal_id: goal for goal in goals}
        self.goal_tree.blockSignals(True)
        self.goal_tree.clear()
        items: dict[str, QTreeWidgetItem] = {}
        for goal in goals:
            items[goal.goal_id] = QTreeWidgetItem([goal.title, goal.status])
            items[goal.goal_id].setData(0, Qt.ItemDataRole.UserRole, goal.goal_id)
        for goal in goals:
            item = items[goal.goal_id]
            parent = items.get(goal.parent_goal_id) if goal.parent_goal_id else None
            if parent is None:
                self.goal_tree.addTopLevelItem(item)
            else:
                parent.addChild(item)
        self.goal_tree.expandAll()
        selected = items.get(selected_id) if selected_id else None
        if selected is None and self.goal_tree.topLevelItemCount():
            selected = self.goal_tree.topLevelItem(0)
        if selected is not None:
            self.goal_tree.setCurrentItem(selected)
            self.selected_goal_id = selected.data(0, Qt.ItemDataRole.UserRole)
        else:
            self.selected_goal_id = None
        self.goal_tree.blockSignals(False)
        self._selection_changed()

        current_parent = self.parent_combo.currentData()
        self.parent_combo.blockSignals(True)
        self.parent_combo.clear()
        self.parent_combo.addItem("Без родительской цели", None)
        for goal in goals:
            if goal.status not in {"completed", "cancelled"}:
                self.parent_combo.addItem(f"{goal.title} · {goal.status}", goal.goal_id)
        if current_parent is not None:
            index = self.parent_combo.findData(current_parent)
            if index >= 0:
                self.parent_combo.setCurrentIndex(index)
        self.parent_combo.blockSignals(False)

    def _selection_changed(self, *_args) -> None:
        item = self.goal_tree.currentItem()
        self.selected_goal_id = (
            item.data(0, Qt.ItemDataRole.UserRole) if item is not None else None
        )
        if not self.selected_goal_id:
            self.details.setPlainText("Целей пока нет. Создай первую цель выше.")
            for button in (
                self.activate_button, self.pause_button, self.resume_button,
                self.complete_button, self.cancel_button,
            ):
                button.setEnabled(False)
            return
        goal = self.runtime.goals.get_goal(self.selected_goal_id)
        children = self.runtime.goals.children(goal.goal_id)
        lines = [
            f"ID: {goal.goal_id}",
            f"Статус: {goal.status}",
            f"Источник: {goal.source}",
            f"Родитель: {goal.parent_goal_id or 'нет'}",
            f"Создана: {goal.created_at}",
            f"Начата: {goal.started_at or 'ещё не активировалась'}",
            f"Завершена: {goal.finished_at or 'нет'}",
            "",
            "Описание:",
            goal.description or "Не указано",
            "",
            "Желаемый результат:",
            goal.desired_outcome or "Не указан",
            "",
            "Метаданные:",
            json.dumps(goal.metadata, ensure_ascii=False, indent=2) if goal.metadata else "Нет",
            "",
            f"Дочерние цели ({len(children)}):",
        ]
        lines.extend(f"• {child.title} [{child.status}]" for child in children)
        self.details.setPlainText("\n".join(lines))
        status = goal.status
        self.activate_button.setEnabled(status == "pending")
        self.pause_button.setEnabled(status == "active")
        self.resume_button.setEnabled(status == "paused")
        self.complete_button.setEnabled(status == "active")
        self.cancel_button.setEnabled(status in {"pending", "active", "paused"})

    def _create_goal(self) -> None:
        try:
            goal = self.runtime.goals.create_goal(
                self.title_input.text(), self.source_input.text(),
                self.description_input.toPlainText(), self.outcome_input.toPlainText(),
                self.parent_combo.currentData(),
            )
        except Exception as exc:
            QMessageBox.warning(self, "Не удалось создать цель", str(exc))
            return
        self.title_input.clear()
        self.description_input.clear()
        self.outcome_input.clear()
        self.selected_goal_id = goal.goal_id
        self.refresh()

    def _run_transition(self, action: str) -> None:
        if not self.selected_goal_id:
            return
        goal = self.runtime.goals.get_goal(self.selected_goal_id)
        rationale, accepted = QMessageBox.getText(
            self, "Обоснование перехода", "Укажи причину изменения статуса:"
        ) if hasattr(QMessageBox, "getText") else ("Изменение статуса из GUI", True)
        if not accepted:
            return
        rationale = rationale.strip()
        if not rationale:
            QMessageBox.warning(self, "Нужно обоснование", "Причина перехода обязательна.")
            return
        try:
            getattr(self.runtime.goals, action)(
                goal.goal_id, "user:desktop_interface", rationale,
                str(uuid4()), goal.status,
            )
        except Exception as exc:
            QMessageBox.warning(self, "Переход цели не выполнен", str(exc))
            return
        self.refresh()

    def _activate(self) -> None:
        self._run_transition("activate")

    def _pause(self) -> None:
        self._run_transition("pause")

    def _resume(self) -> None:
        self._run_transition("resume")

    def _complete(self) -> None:
        self._run_transition("complete")

    def _cancel(self) -> None:
        self._run_transition("cancel")
