"""Task management view backed only by persisted TaskService records."""
from __future__ import annotations

import json

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox, QDoubleSpinBox, QFormLayout, QGroupBox, QHBoxLayout, QLabel,
    QLineEdit, QListWidget, QListWidgetItem, QMessageBox, QPlainTextEdit,
    QPushButton, QSplitter, QVBoxLayout, QWidget,
)

from neurocore.core.runtime import NeuroCore


class TasksTab(QWidget):
    def __init__(self, runtime: NeuroCore) -> None:
        super().__init__()
        self.runtime = runtime
        self.selected_task_id: str | None = None
        self._build_ui()
        self.refresh()

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        intro = QLabel(
            "Задачи — долговременные намерения с явным источником и жизненным циклом. "
            "Рабочая память остаётся отдельным временным контекстом, который можно связать с задачей."
        )
        intro.setWordWrap(True)
        outer.addWidget(intro)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        left = QWidget()
        left_layout = QVBoxLayout(left)

        create_group = QGroupBox("Создать задачу")
        form = QFormLayout(create_group)
        self.title_input = QLineEdit()
        self.title_input.setPlaceholderText("Название задачи")
        self.description_input = QPlainTextEdit()
        self.description_input.setPlaceholderText("Описание и ожидаемый результат…")
        self.description_input.setMaximumHeight(90)
        self.source_input = QLineEdit("user:desktop_interface")
        self.priority_input = QDoubleSpinBox()
        self.priority_input.setRange(0.0, 1.0)
        self.priority_input.setSingleStep(0.05)
        self.priority_input.setValue(0.5)
        self.create_button = QPushButton("Сохранить задачу")
        self.create_button.clicked.connect(self._create_task)
        form.addRow("Название:", self.title_input)
        form.addRow("Описание:", self.description_input)
        form.addRow("Источник:", self.source_input)
        form.addRow("Приоритет:", self.priority_input)
        form.addRow(self.create_button)
        left_layout.addWidget(create_group)

        filter_row = QHBoxLayout()
        filter_row.addWidget(QLabel("Показывать:"))
        self.status_filter = QComboBox()
        self.status_filter.addItem("Все", None)
        self.status_filter.addItem("Ожидают", "pending")
        self.status_filter.addItem("Активные", "active")
        self.status_filter.addItem("Приостановленные", "paused")
        self.status_filter.addItem("Завершённые", "completed")
        self.status_filter.addItem("Отменённые", "cancelled")
        self.status_filter.currentIndexChanged.connect(self.refresh)
        filter_row.addWidget(self.status_filter, 1)
        left_layout.addLayout(filter_row)

        self.task_list = QListWidget()
        self.task_list.currentItemChanged.connect(self._selection_changed)
        left_layout.addWidget(self.task_list, 1)
        splitter.addWidget(left)

        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.addWidget(QLabel("СВЕДЕНИЯ О ЗАДАЧЕ"))
        self.details = QPlainTextEdit()
        self.details.setReadOnly(True)
        right_layout.addWidget(self.details, 1)

        self.interruption_reason = QLineEdit()
        self.interruption_reason.setPlaceholderText("Причина прерывания")
        right_layout.addWidget(self.interruption_reason)
        actions = QHBoxLayout()
        self.activate_button = QPushButton("Активировать")
        self.interrupt_button = QPushButton("Прервать")
        self.resume_button = QPushButton("Возобновить")
        self.complete_button = QPushButton("Завершить")
        self.cancel_button = QPushButton("Отменить")
        for button in (self.activate_button, self.interrupt_button, self.resume_button,
                       self.complete_button, self.cancel_button):
            actions.addWidget(button)
        self.activate_button.clicked.connect(self._activate)
        self.interrupt_button.clicked.connect(self._interrupt)
        self.resume_button.clicked.connect(self._resume)
        self.complete_button.clicked.connect(self._complete)
        self.cancel_button.clicked.connect(self._cancel)
        right_layout.addLayout(actions)

        context_group = QGroupBox("Связать рабочий контекст с задачей")
        context_form = QFormLayout(context_group)
        self.context_combo = QComboBox()
        self.attach_context_button = QPushButton("Связать контекст")
        self.attach_context_button.clicked.connect(self._attach_context)
        context_form.addRow("Контекст:", self.context_combo)
        context_form.addRow(self.attach_context_button)
        right_layout.addWidget(context_group)

        goal_group = QGroupBox("Связать задачу с целью")
        goal_form = QFormLayout(goal_group)
        self.goal_combo = QComboBox()
        self.assign_goal_button = QPushButton("Назначить цель")
        self.unassign_goal_button = QPushButton("Снять цель")
        self.assign_goal_button.clicked.connect(self._assign_goal)
        self.unassign_goal_button.clicked.connect(self._unassign_goal)
        goal_form.addRow("Цель:", self.goal_combo)
        goal_form.addRow(self.assign_goal_button, self.unassign_goal_button)
        right_layout.addWidget(goal_group)

        splitter.addWidget(right)
        splitter.setSizes([470, 950])
        outer.addWidget(splitter)

    def refresh(self, *_args) -> None:
        status = self.status_filter.currentData()
        tasks = self.runtime.tasks.list_tasks(status=status, limit=500)
        self.task_list.blockSignals(True)
        self.task_list.clear()
        selected = None
        for task in tasks:
            row = QListWidgetItem(f"[{task.status}] · {task.priority:.2f} · {task.title}")
            row.setData(Qt.ItemDataRole.UserRole, task.task_id)
            self.task_list.addItem(row)
            if task.task_id == self.selected_task_id:
                selected = row
        if selected is None and self.task_list.count():
            selected = self.task_list.item(0)
        if selected is not None:
            self.task_list.setCurrentItem(selected)
            self.selected_task_id = selected.data(Qt.ItemDataRole.UserRole)
        else:
            self.selected_task_id = None
        self.task_list.blockSignals(False)
        self._selection_changed()

    def _selection_changed(self, *_args) -> None:
        task_id = self.selected_task_id
        if self.task_list.currentItem() is not None:
            task_id = self.task_list.currentItem().data(Qt.ItemDataRole.UserRole)
            self.selected_task_id = task_id
        if not task_id:
            self.details.setPlainText("Задач пока нет. Создай первую задачу выше.")
            for button in (self.activate_button, self.interrupt_button, self.resume_button,
                           self.complete_button, self.cancel_button, self.attach_context_button,
                           self.assign_goal_button, self.unassign_goal_button):
                button.setEnabled(False)
            self._refresh_contexts()
            self._refresh_goals()
            return

        task = self.runtime.tasks.get_task(task_id)
        interruptions = self.runtime.tasks.interruptions(task_id)
        contexts = [item for item in self.runtime.working_memory.list_contexts()
                    if item.task_id == task_id]
        lines = [
            f"ID: {task.task_id}",
            f"Статус: {task.status}",
            f"Приоритет: {task.priority:.2f}",
            f"Источник: {task.source}",
            f"Цель: {task.goal_id or 'не назначена'}",
            f"Создана: {task.created_at}",
            f"Начата: {task.started_at or 'ещё не активировалась'}",
            f"Завершена: {task.finished_at or 'нет'}",
            "",
            "Описание:",
            task.description or "Не указано",
            "",
            "Метаданные:",
            json.dumps(task.metadata, ensure_ascii=False, indent=2) if task.metadata else "Нет",
            "",
            f"Связанные рабочие контексты ({len(contexts)}):",
        ]
        lines.extend(f"• {item.name} [{item.context_id}]" for item in contexts)
        lines.extend(["", f"История прерываний ({len(interruptions)}):"])
        if interruptions:
            lines.extend(
                f"• {item.occurred_at} · {item.status} · {item.reason} · источник: {item.source}"
                for item in interruptions
            )
        else:
            lines.append("Нет")
        self.details.setPlainText("\n".join(lines))

        status = task.status
        self.activate_button.setEnabled(status == "pending")
        self.interrupt_button.setEnabled(status == "active")
        self.resume_button.setEnabled(status == "paused")
        self.complete_button.setEnabled(status == "active")
        self.cancel_button.setEnabled(status not in {"completed", "cancelled"})
        self._refresh_contexts()
        self.attach_context_button.setEnabled(status not in {"completed", "cancelled"}
                                              and self.context_combo.count() > 0)
        self._refresh_goals(task.goal_id)
        self.unassign_goal_button.setEnabled(task.goal_id is not None)
        selected_goal_id = self.goal_combo.currentData()
        selected_goal = next(
            (goal for goal in self.runtime.goals.list_goals(limit=1000)
             if goal.goal_id == selected_goal_id),
            None,
        )
        self.assign_goal_button.setEnabled(
            selected_goal is not None
            and selected_goal.status not in {"completed", "cancelled"}
            and selected_goal.goal_id != task.goal_id
        )

    def _refresh_contexts(self) -> None:
        current = self.context_combo.currentData() if hasattr(self, "context_combo") else None
        self.context_combo.blockSignals(True)
        self.context_combo.clear()
        for context in self.runtime.working_memory.list_contexts():
            if context.task_id in {None, self.selected_task_id}:
                self.context_combo.addItem(f"{context.name} · {context.status}", context.context_id)
        if current:
            index = self.context_combo.findData(current)
            if index >= 0:
                self.context_combo.setCurrentIndex(index)
        self.context_combo.blockSignals(False)

    def _refresh_goals(self, selected_goal_id: str | None = None) -> None:
        if not hasattr(self, "goal_combo"):
            return
        current = selected_goal_id
        self.goal_combo.blockSignals(True)
        self.goal_combo.clear()
        self.goal_combo.addItem("Выбери цель…", None)
        for goal in self.runtime.goals.list_goals(limit=1000):
            self.goal_combo.addItem(f"{goal.title} · {goal.status}", goal.goal_id)
        if current:
            index = self.goal_combo.findData(current)
            if index >= 0:
                self.goal_combo.setCurrentIndex(index)
        self.goal_combo.blockSignals(False)

    def _assign_goal(self) -> None:
        goal_id = self.goal_combo.currentData()
        if not goal_id or not self.selected_task_id:
            return
        self._run(lambda: self.runtime.tasks.assign_goal(
            self.selected_task_id, goal_id, "user:desktop_interface"
        ))

    def _unassign_goal(self) -> None:
        if not self.selected_task_id:
            return
        self._run(lambda: self.runtime.tasks.unassign_goal(
            self.selected_task_id, "user:desktop_interface"
        ))

    def _run(self, action) -> None:
        try:
            action()
        except Exception as exc:
            QMessageBox.warning(self, "Операция с задачей не выполнена", str(exc))
            return
        self.refresh()

    def _create_task(self) -> None:
        try:
            task = self.runtime.tasks.create_task(
                self.title_input.text(), self.source_input.text(),
                self.description_input.toPlainText(), self.priority_input.value(),
            )
        except Exception as exc:
            QMessageBox.warning(self, "Не удалось создать задачу", str(exc))
            return
        self.title_input.clear()
        self.description_input.clear()
        self.selected_task_id = task.task_id
        self.refresh()

    def _activate(self) -> None:
        self._run(lambda: self.runtime.tasks.activate(self.selected_task_id))

    def _interrupt(self) -> None:
        self._run(lambda: self.runtime.tasks.interrupt(
            self.selected_task_id, self.interruption_reason.text(), "user:desktop_interface"
        ))
        self.interruption_reason.clear()

    def _resume(self) -> None:
        self._run(lambda: self.runtime.tasks.resume(self.selected_task_id))

    def _complete(self) -> None:
        self._run(lambda: self.runtime.tasks.complete(self.selected_task_id))

    def _cancel(self) -> None:
        answer = QMessageBox.question(
            self, "Отменить задачу?",
            "Задача будет помечена как отменённая. История прерываний сохранится.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer == QMessageBox.StandardButton.Yes:
            self._run(lambda: self.runtime.tasks.cancel(self.selected_task_id))

    def _attach_context(self) -> None:
        context_id = self.context_combo.currentData()
        if not context_id or not self.selected_task_id:
            return
        self._run(lambda: self.runtime.tasks.attach_context(self.selected_task_id, context_id))
