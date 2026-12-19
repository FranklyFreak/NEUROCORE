"""Embedded streaming chat UI for the local Chronicle model."""
from __future__ import annotations

from PySide6.QtCore import QObject, QRunnable, QThreadPool, Signal
from PySide6.QtWidgets import (
    QHBoxLayout, QLabel, QMessageBox, QPlainTextEdit, QPushButton,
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


class ChronicleChatTab(QWidget):
    """Chat presentation only; all model and conversation work stays in services."""

    def __init__(self, runtime: NeuroCore) -> None:
        super().__init__()
        self.runtime = runtime
        self.pool = QThreadPool(self)
        self._worker: _ChatWorker | None = None
        self._busy = False
        self._stream_started = False
        self._build_ui()
        self._render_history()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        self.status = QLabel("Чат с Хроникой. История диалога отделена от долговременной памяти.")
        self.status.setWordWrap(True)
        root.addWidget(self.status)
        self.transcript = QPlainTextEdit()
        self.transcript.setReadOnly(True)
        self.transcript.setMaximumBlockCount(3000)
        self.transcript.setPlaceholderText("Подключи Хронику на вкладке «Когнитивный цикл», затем начни диалог.")
        root.addWidget(self.transcript, 1)
        self.input = QPlainTextEdit()
        self.input.setPlaceholderText("Сообщение Хронике… (Ctrl+Enter — отправить)")
        self.input.setMaximumHeight(110)
        root.addWidget(self.input)
        controls = QHBoxLayout()
        self.send_button = QPushButton("Отправить")
        self.cancel_button = QPushButton("Стоп")
        self.clear_button = QPushButton("Очистить диалог")
        controls.addWidget(self.send_button)
        controls.addWidget(self.cancel_button)
        controls.addStretch(1)
        controls.addWidget(self.clear_button)
        root.addLayout(controls)
        self.send_button.clicked.connect(self.send_message)
        self.cancel_button.clicked.connect(self.cancel_request)
        self.clear_button.clicked.connect(self.clear_dialog)
        self.cancel_button.setEnabled(False)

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
        self.status.setText("Хроника отвечает…")
        self.send_button.setEnabled(False)
        self.cancel_button.setEnabled(True)
        self.clear_button.setEnabled(False)
        worker = _ChatWorker(self.runtime, user_text)
        worker.setAutoDelete(False)
        worker.signals.delta.connect(self._on_delta)
        worker.signals.finished.connect(self._on_finished)
        worker.signals.failed.connect(self._on_failed)
        self._worker = worker
        self.pool.start(worker)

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
        self._render_history()
        self.status.setText("Ответ получен. Диалог не изменяет когнитивную память и состояние системы.")
        self._update_controls()

    def _on_failed(self, error: str) -> None:
        self._worker = None
        self._busy = False
        self.status.setText(f"Ошибка запроса: {error}")
        self.transcript.appendPlainText(f"\n[Запрос не завершён: {error}]")
        self._update_controls()

    def _update_controls(self) -> None:
        self.send_button.setEnabled(self.runtime.chronicle_connected and not self._busy)
        self.cancel_button.setEnabled(self._busy)
        self.clear_button.setEnabled(not self._busy)

    def cancel_request(self) -> None:
        if not self._busy:
            return
        self.status.setText("Запрошена остановка ответа Хроники…")
        self.runtime.conversation.cancel()

    def clear_dialog(self) -> None:
        if self._busy:
            return
        answer = QMessageBox.question(
            self, "Очистить диалог",
            "Удалить историю только этого диалога? Долговременная память и журнал событий останутся без изменений.",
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
            self.send_button.setEnabled(connected)
            if not connected:
                self.status.setText("Хроника отключена. Подключи её на вкладке «Когнитивный цикл».")

    def shutdown(self) -> bool:
        if self._busy:
            self.runtime.conversation.cancel()
        timeout_ms = 310000
        if not self.pool.waitForDone(timeout_ms):
            return False
        self._worker = None
        return True
