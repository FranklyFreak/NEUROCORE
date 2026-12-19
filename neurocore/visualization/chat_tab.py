"""Embedded streaming chat UI for the local Chronicle model."""
from __future__ import annotations

from PySide6.QtCore import QObject, QRunnable, QThreadPool, Signal
from PySide6.QtWidgets import (
    QCheckBox, QFormLayout, QGroupBox, QHBoxLayout, QLabel, QMessageBox, QPlainTextEdit, QPushButton,
    QVBoxLayout, QWidget,
)

from neurocore.core.runtime import NeuroCore


class _ChatSignals(QObject):
    delta = Signal(str, object)
    finished = Signal(object)
    failed = Signal(str)


class _ChatWorker(QRunnable):
    def __init__(self, runtime: NeuroCore, user_text: str) -> None:
        super().__init__()
        self.runtime = runtime
        self.user_text = user_text
        self.signals = _ChatSignals()

    def run(self) -> None:
        try:
            result = self.runtime.conversation.send(
                self.user_text,
                on_delta=lambda fragment, ttft: self.signals.delta.emit(fragment, ttft),
            )
            self.signals.finished.emit(result)
        except Exception as exc:
            self.signals.failed.emit(f"{type(exc).__name__}: {exc}")


class _ProposalWorker(QRunnable):
    def __init__(self, runtime: NeuroCore, intent: str) -> None:
        super().__init__()
        self.runtime = runtime
        self.intent = intent
        self.signals = _ChatSignals()

    def run(self) -> None:
        try:
            self.signals.finished.emit(self.runtime.agent.propose(self.intent))
        except Exception as exc:
            self.signals.failed.emit(f"{type(exc).__name__}: {exc}")


class ChronicleChatTab(QWidget):
    """Chat presentation only; all model and conversation work stays in services."""

    def __init__(self, runtime: NeuroCore) -> None:
        super().__init__()
        self.runtime = runtime
        self.pool = QThreadPool(self)
        self._worker: QRunnable | None = None
        self._busy = False
        self._active_kind: str | None = None
        self._stream_started = False
        self._build_ui()
        self._render_history()
        self._update_controls()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        self.status = QLabel("Чат с Хроникой. История диалога отделена от долговременной памяти.")
        self.status.setWordWrap(True)
        root.addWidget(self.status)
        permissions = QGroupBox("Автономные полномочия Хроники")
        permission_layout = QVBoxLayout(permissions)
        permission_note = QLabel(
            "По умолчанию всё выключено. Разрешения действуют только до закрытия приложения; "
            "модель не может выдавать их себе."
        )
        permission_note.setWordWrap(True)
        permission_layout.addWidget(permission_note)
        self.permission_checks = {}
        permission_labels = {
            "task.create": "Автоматически создавать задачи",
            "goal.create": "Автоматически создавать цели",
            "working_memory.add_text": "Автоматически добавлять записи в рабочую память",
            "working_memory.select_context": "Автоматически переключать рабочий контекст",
            "working_memory.set_priority": "Автоматически менять приоритет элементов внимания",
            "attention.recompute": "Автоматически пересчитывать внимание",
            "memory.create": "Автоматически сохранять воспоминания и знания",
            "concept.create": "Автоматически создавать понятия",
        }
        for action_type, label in permission_labels.items():
            checkbox = QCheckBox(label)
            checkbox.setChecked(self.runtime.agent.auto_allowed(action_type))
            checkbox.toggled.connect(
                lambda enabled, kind=action_type: self.runtime.agent.set_auto_allowed(kind, enabled)
            )
            self.permission_checks[action_type] = checkbox
            permission_layout.addWidget(checkbox)
        root.addWidget(permissions)
        self.transcript = QPlainTextEdit()
        self.transcript.setReadOnly(True)
        self.transcript.setMaximumBlockCount(3000)
        self.transcript.setPlaceholderText("Подключи Хронику на вкладке «Когнитивный цикл», затем начни диалог.")
        root.addWidget(self.transcript, 1)
        self.input = QPlainTextEdit()
        self.input.setPlaceholderText("Сообщение Хронике…")
        self.input.setMaximumHeight(110)
        root.addWidget(self.input)
        controls = QHBoxLayout()
        self.send_button = QPushButton("Отправить")
        self.propose_button = QPushButton("Предложить действие")
        self.autonomous_button = QPushButton("Самостоятельный ход")
        self.cancel_button = QPushButton("Стоп")
        self.clear_button = QPushButton("Очистить диалог")
        controls.addWidget(self.send_button)
        controls.addWidget(self.propose_button)
        controls.addWidget(self.autonomous_button)
        controls.addWidget(self.cancel_button)
        controls.addStretch(1)
        controls.addWidget(self.clear_button)
        root.addLayout(controls)
        self.send_button.clicked.connect(self.send_message)
        self.propose_button.clicked.connect(self.propose_action)
        self.autonomous_button.clicked.connect(self.autonomous_step)
        self.cancel_button.clicked.connect(self.cancel_request)
        self.clear_button.clicked.connect(self.clear_dialog)
        self.cancel_button.setEnabled(False)
        self.propose_button.setEnabled(False)
        self.autonomous_button.setEnabled(False)

    def _render_history(self) -> None:
        lines = []
        for message in self.runtime.conversation.history():
            label = "Ты" if message.role == "user" else "Хроника"
            lines.append(f"{label}:\n{message.content}")
        self.transcript.setPlainText("\n\n".join(lines))

    def send_message(self) -> None:
        if self._busy:
            return
        if not self.runtime.chronicle_connected:
            self.status.setText("Сначала подключи локальную модель Хроника на вкладке «Когнитивный цикл».")
            return
        if self.runtime.cognitive_cycle.snapshot()["state"] != "stopped":
            self.status.setText("Для чата останови планировщик когнитивного цикла.")
            return
        user_text = self.input.toPlainText().strip()
        if not user_text:
            return
        if len(user_text) > self.runtime.conversation.max_message_chars:
            self.status.setText(
                f"Сообщение слишком длинное. Лимит: {self.runtime.conversation.max_message_chars} символов."
            )
            return
        self.input.clear()
        if self.transcript.toPlainText():
            self.transcript.appendPlainText("")
        self.transcript.appendPlainText(f"Ты:\n{user_text}\n\nХроника:")
        self._stream_started = True
        self._busy = True
        self._active_kind = "chat"
        self.status.setText("Хроника отвечает…")
        self.send_button.setEnabled(False)
        self.propose_button.setEnabled(False)
        self.autonomous_button.setEnabled(False)
        self.cancel_button.setEnabled(True)
        self.clear_button.setEnabled(False)
        worker = _ChatWorker(self.runtime, user_text)
        worker.setAutoDelete(False)
        worker.signals.delta.connect(self._on_delta)
        worker.signals.finished.connect(self._on_finished)
        worker.signals.failed.connect(self._on_failed)
        self._worker = worker
        self.pool.start(worker)

    def propose_action(self) -> None:
        request = self.input.toPlainText().strip()
        if not request:
            self.status.setText("Опиши, какое действие Хроника должна предложить.")
            return
        self._start_agent_proposal(request)

    def autonomous_step(self) -> None:
        self._start_agent_proposal(
            "Самостоятельно оцени текущее фактическое состояние NEUROCORE по переданному контексту. "
            "Выбери ровно одно полезное действие из разрешённого списка, если оно действительно необходимо. "
            "Не создавай вымышленные цели, задачи, воспоминания, понятия или контексты. "
            "Если безопасное полезное действие не обосновано реальными данными, верни action_type none."
        )

    def _start_agent_proposal(self, request: str) -> None:
        if self._busy:
            return
        if not self.runtime.chronicle_connected:
            self.status.setText("Сначала подключи Хронику.")
            return
        if self.runtime.cognitive_cycle.snapshot()["state"] != "stopped":
            self.status.setText("Останови когнитивный цикл перед предложением действия.")
            return
        history = self.runtime.conversation.history()
        dialogue = "\n".join(
            ("Пользователь: " if item.role == "user" else "Хроника: ") + item.content
            for item in history[-8:]
        )
        intent = (f"Контекст последнего диалога:\n{dialogue}\n\nНовая просьба пользователя:\n{request}")[-12000:]
        self._busy = True
        self._active_kind = "proposal"
        self.status.setText("Хроника формирует предложение. Никакие изменения пока не выполняются…")
        self.send_button.setEnabled(False)
        self.propose_button.setEnabled(False)
        self.autonomous_button.setEnabled(False)
        self.cancel_button.setEnabled(True)
        self.clear_button.setEnabled(False)
        worker = _ProposalWorker(self.runtime, intent)
        worker.setAutoDelete(False)
        worker.signals.finished.connect(self._on_proposal_ready)
        worker.signals.failed.connect(self._on_failed)
        self._worker = worker
        self.pool.start(worker)

    def _on_proposal_ready(self, proposal: object) -> None:
        self._worker = None
        self._busy = False
        self._active_kind = None
        self._update_controls()
        import json
        if self.runtime.agent.auto_allowed(proposal.action_type):
            try:
                result = self.runtime.agent.execute(proposal.proposal_id, approved=False)
                self.status.setText(
                    f"Автономное действие выполнено: {proposal.action_type} · {type(result).__name__}"
                )
            except Exception as exc:
                self.status.setText(f"Автономное действие не выполнено: {type(exc).__name__}: {exc}")
            self._update_controls()
            return
        details = (
            f"Действие: {proposal.action_type}\n"
            f"Намерение: {proposal.intent}\n"
            f"Аргументы:\n{json.dumps(proposal.arguments, ensure_ascii=False, indent=2)}\n\n"
            f"Обоснование: {proposal.rationale}\n"
            f"Ожидаемый эффект: {proposal.expected_effect}\n"
            f"Риск: {proposal.risk}\n\n"
            "Выполнить это действие через штатный сервис NEUROCORE?"
        )
        answer = QMessageBox.question(
            self, "Подтверждение действия Хроники", details,
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        try:
            if answer == QMessageBox.StandardButton.Yes:
                result = self.runtime.agent.execute(proposal.proposal_id, approved=True)
                self.status.setText(
                    f"Действие выполнено: {proposal.action_type} · {type(result).__name__}"
                )
            else:
                self.runtime.agent.reject(proposal.proposal_id)
                self.status.setText("Предложение отклонено. Состояние системы не изменено.")
        except Exception as exc:
            self.status.setText(f"Действие не выполнено: {type(exc).__name__}: {exc}")
        self._update_controls()

    def _on_delta(self, fragment: str, ttft_ms: object) -> None:
        cursor = self.transcript.textCursor()
        cursor.movePosition(cursor.MoveOperation.End)
        cursor.insertText(fragment)
        self.transcript.setTextCursor(cursor)
        if ttft_ms is not None:
            self.status.setText(f"Хроника отвечает · TTFT {ttft_ms} мс")

    def _on_finished(self, message: object) -> None:
        self._worker = None
        self._busy = False
        self._active_kind = None
        self._render_history()
        self.status.setText("Ответ получен. Диалог не изменяет когнитивную память и состояние системы.")
        self._update_controls()

    def _on_failed(self, error: str) -> None:
        self._worker = None
        self._busy = False
        self._active_kind = None
        self.status.setText(f"Ошибка запроса: {error}")
        self.transcript.appendPlainText(f"\n[Запрос не завершён: {error}]")
        self._update_controls()

    def _update_controls(self) -> None:
        self.send_button.setEnabled(self.runtime.chronicle_connected and not self._busy)
        self.propose_button.setEnabled(self.runtime.chronicle_connected and not self._busy)
        self.autonomous_button.setEnabled(self.runtime.chronicle_connected and not self._busy)
        self.cancel_button.setEnabled(self._busy)
        self.clear_button.setEnabled(not self._busy)

    def cancel_request(self) -> None:
        if not self._busy:
            return
        self.status.setText("Запрошена остановка ответа Хроники…")
        if self._active_kind == "proposal":
            self.runtime.agent.cancel()
        else:
            self.runtime.conversation.cancel()

    def clear_dialog(self) -> None:
        if self._busy:
            return
        answer = QMessageBox.question(
            self, "Очистить диалог",
            "Удалить только историю диалога? Долговременная память и рабочее состояние сохранятся; в общем журнале останется запись об очистке.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        try:
            deleted = self.runtime.conversation.clear_history()
            self.transcript.clear()
            self.status.setText(f"История диалога очищена. Удалено сообщений: {deleted}.")
        except Exception as exc:
            self.status.setText(f"Не удалось очистить диалог: {type(exc).__name__}: {exc}")

    def refresh_connection_state(self) -> None:
        if not self._busy:
            connected = self.runtime.chronicle_connected
            self.send_button.setEnabled(connected and not self._busy)
            self.propose_button.setEnabled(connected and not self._busy)
            self.autonomous_button.setEnabled(connected and not self._busy)
            if not connected:
                self.status.setText("Хроника отключена. Подключи её на вкладке «Когнитивный цикл».")

    def shutdown(self) -> bool:
        if self._busy:
            if self._active_kind == "proposal":
                self.runtime.agent.cancel()
            else:
                self.runtime.conversation.cancel()
        timeout_ms = 310000
        if not self.pool.waitForDone(timeout_ms):
            return False
        self._worker = None
        return True
