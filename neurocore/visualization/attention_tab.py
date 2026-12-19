"""Desktop observer and explicit current-context controls for attention."""
from __future__ import annotations

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import (
    QComboBox, QHBoxLayout, QLabel, QListWidget, QListWidgetItem, QMessageBox,
    QPlainTextEdit, QPushButton, QVBoxLayout, QWidget,
)

from neurocore.core.runtime import NeuroCore


class AttentionTab(QWidget):
    def __init__(self, runtime: NeuroCore) -> None:
        super().__init__()
        self.runtime = runtime
        self._build_ui()
        self.refresh()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.refresh)
        self.timer.start(1500)

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.addWidget(QLabel("Текущий контекст выбирается явно. Внимание не переключает контексты самостоятельно."))

        controls = QHBoxLayout()
        self.context_combo = QComboBox()
        self.select_button = QPushButton("Сделать текущим")
        self.clear_button = QPushButton("Снять текущий контекст")
        self.clear_focus_button = QPushButton("Сбросить фокус и пересчитать")
        self.recompute_button = QPushButton("Пересчитать внимание")
        self.select_button.clicked.connect(self._select_context)
        self.context_combo.currentIndexChanged.connect(self._update_controls)
        self.clear_button.clicked.connect(self._clear_context)
        self.clear_focus_button.clicked.connect(self._clear_focus)
        self.recompute_button.clicked.connect(self._recompute)
        controls.addWidget(QLabel("Активный контекст:"))
        controls.addWidget(self.context_combo, 1)
        controls.addWidget(self.select_button)
        controls.addWidget(self.clear_button)
        controls.addWidget(self.clear_focus_button)
        controls.addWidget(self.recompute_button)
        root.addLayout(controls)

        self.current_label = QLabel("Текущий контекст не выбран.")
        self.current_label.setWordWrap(True)
        root.addWidget(self.current_label)

        columns = QHBoxLayout()
        left = QVBoxLayout()
        left.addWidget(QLabel("РЕАЛЬНЫЕ КАНДИДАТЫ И ИХ SALIENCE"))
        self.candidate_list = QListWidget()
        self.candidate_list.currentItemChanged.connect(self._show_candidate)
        left.addWidget(self.candidate_list, 1)
        right = QVBoxLayout()
        right.addWidget(QLabel("ОБЪЯСНЕНИЕ ВЫБРАННОГО ЭЛЕМЕНТА"))
        self.explanation = QPlainTextEdit()
        self.explanation.setReadOnly(True)
        right.addWidget(self.explanation, 1)
        columns.addLayout(left, 3)
        columns.addLayout(right, 2)
        root.addLayout(columns, 2)

        root.addWidget(QLabel("ИСТОРИЯ РЕШЕНИЙ ВНИМАНИЯ"))
        self.decision_list = QListWidget()
        root.addWidget(self.decision_list, 1)

    def refresh(self) -> None:
        current = self.runtime.working_memory.get_current_context()
        selected = self.context_combo.currentData()
        self.context_combo.blockSignals(True)
        self.context_combo.clear()
        self.context_combo.addItem("Выбери активный контекст…", None)
        for context in self.runtime.working_memory.list_contexts("active"):
            self.context_combo.addItem(
                f"{context.name} · {context.context_id[:8]}", context.context_id,
            )
        desired = current.context_id if current else selected
        if desired:
            index = self.context_combo.findData(desired)
            if index >= 0:
                self.context_combo.setCurrentIndex(index)
        self.context_combo.blockSignals(False)
        self._update_controls()

        self.candidate_list.clear()
        self.decision_list.clear()
        self.explanation.clear()
        if current is None:
            self.current_label.setText("Текущий контекст не выбран. Автоматический фокус не рассчитывается.")
            self.clear_button.setEnabled(False)
            self.recompute_button.setEnabled(False)
            return

        self.current_label.setText(
            f"Текущий контекст: {current.name} · {current.context_id} · задача: {current.task_id or 'не связана'}"
        )
        self.clear_button.setEnabled(True)
        self.recompute_button.setEnabled(True)
        evaluation = self.runtime.attention.evaluate()
        items = {
            item.item_id: item
            for item in self.runtime.working_memory.list_items(current.context_id, "active")
        }
        for candidate in evaluation.candidates:
            item = items[candidate["item_id"]]
            flags = []
            if candidate["manual_override"]:
                flags.append("ручной фокус")
            if candidate["legacy_focus"]:
                flags.append("legacy-защита")
            if candidate["active_work_relevance"]:
                flags.append("активная работа")
            detail = ", ".join(flags) if flags else "автоматический кандидат"
            label = f"{item.content[:110]}  |  приоритет {item.priority:.2f}  |  {detail}"
            entry = QListWidgetItem(label)
            entry.setData(256, candidate)
            self.candidate_list.addItem(entry)
        if self.candidate_list.count():
            self.candidate_list.setCurrentRow(0)
        else:
            self.explanation.setPlainText("В выбранном контексте нет активных элементов.")
        for decision in self.runtime.attention.decisions(current.context_id, 30):
            label = (
                f"{decision['occurred_at']} · {decision['reason']} · "
                f"{decision['selected_item_id'] or 'пустой фокус'}"
            )
            self.decision_list.addItem(label)

    def _update_controls(self, *_args) -> None:
        self.select_button.setEnabled(self.context_combo.currentData() is not None)
        current = self.runtime.working_memory.get_current_context()
        self.clear_button.setEnabled(current is not None)
        self.clear_focus_button.setEnabled(current is not None)
        self.recompute_button.setEnabled(current is not None)

    def _show_candidate(self, current, previous=None) -> None:
        if current is None:
            self.explanation.clear()
            return
        candidate = current.data(256)
        self.explanation.setPlainText(
            f"ID: {candidate['item_id']}\n"
            f"Источник фокуса: {candidate['focus_source'] or 'нет'}\n"
            f"Ручной override: {'да' if candidate['manual_override'] else 'нет'}\n"
            f"Связь с активной работой: {'да' if candidate['active_work_relevance'] else 'нет'}\n"
            f"Приоритет: {candidate['priority']:.3f}\n"
            f"Обновлён: {candidate['updated_at']}\n"
            f"Создан: {candidate['created_at']}"
        )

    def _select_context(self) -> None:
        context_id = self.context_combo.currentData()
        if not context_id:
            return
        try:
            self.runtime.working_memory.select_current_context(context_id, "user:desktop_gui")
            self.refresh()
        except Exception as exc:
            QMessageBox.warning(self, "Внимание", str(exc))

    def _clear_context(self) -> None:
        try:
            self.runtime.working_memory.clear_current_context("user:desktop_gui")
            self.refresh()
        except Exception as exc:
            QMessageBox.warning(self, "Внимание", str(exc))

    def _clear_focus(self) -> None:
        current = self.runtime.working_memory.get_current_context()
        if current is None:
            return
        try:
            self.runtime.working_memory.clear_focus(current.context_id, "user:desktop_gui")
            self.refresh()
        except Exception as exc:
            QMessageBox.warning(self, "Внимание", str(exc))

    def _recompute(self) -> None:
        try:
            self.runtime.attention.recompute()
            self.refresh()
        except Exception as exc:
            QMessageBox.warning(self, "Внимание", str(exc))
