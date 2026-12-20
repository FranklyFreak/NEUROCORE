"""Embedded streaming chat UI for the local Chronicle model."""
from __future__ import annotations

from PySide6.QtCore import QObject, QRunnable, QThreadPool, QTimer, Signal, Qt
from PySide6.QtWidgets import (
    QCheckBox, QFormLayout, QGroupBox, QHBoxLayout, QLabel, QMessageBox, QPlainTextEdit, QPushButton,
    QVBoxLayout, QWidget, QScrollArea, QInputDialog,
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
        proposal = None
        proposal_error = None
        tool_result = None
        executed_action = None
        try:
            self.runtime.file_sandbox.reset_stop()
            # Route every user turn before the conversational reply. The live
            # Runtime capability catalog, not prompt-snapshot truncation, is authoritative.
            try:
                proposal = self.runtime.agent.propose_if_needed(
                    "Проверь, требуется ли инструментальное действие для сообщения пользователя. "
                    "Если требуется, выбери только одну зарегистрированную возможность.\\n\\n"
                    + self.user_text
                )
                if proposal is not None and proposal.action_type in self.runtime.agent.READ_ONLY_ACTIONS:
                    executed_action = proposal.action_type
                    tool_result = self.runtime.agent.execute_read_only(proposal.proposal_id)
                    if executed_action == "file.read" and isinstance(tool_result, dict):
                        if tool_result.get("is_binary"):
                            tool_result = {
                                "path": tool_result.get("path"),
                                "size_bytes": tool_result.get("size_bytes"),
                                "offset_bytes": tool_result.get("offset_bytes"),
                                "next_offset_bytes": tool_result.get("next_offset_bytes"),
                                "eof": tool_result.get("eof"),
                                "truncated": tool_result.get("truncated"),
                                "encoding": "base64",
                                "is_binary": True,
                                "bytes_read": True,
                                "note": "Binary bytes were read successfully. Raw base64 is intentionally not inserted into the conversational prompt.",
                            }
                        else:
                            text_chunk = str(tool_result.get("content_text", ""))
                            included_text = text_chunk[:1200]
                            included_bytes = len(included_text.encode("utf-8"))
                            next_offset = int(tool_result.get("offset_bytes", 0)) + included_bytes
                            total_size = int(tool_result.get("size_bytes", 0))
                            tool_result = {
                                "path": tool_result.get("path"),
                                "size_bytes": total_size,
                                "offset_bytes": tool_result.get("offset_bytes"),
                                "next_offset_bytes": next_offset,
                                "eof": next_offset >= total_size,
                                "truncated": next_offset < total_size,
                                "encoding": "utf-8",
                                "is_binary": False,
                                "content_text": included_text,
                                "content_text_truncated": len(text_chunk) > len(included_text),
                            }
                    proposal = None
            except Exception as exc:
                proposal_error = f"{type(exc).__name__}: {exc}"
                proposal = None

            result = self.runtime.conversation.send(
                self.user_text,
                on_delta=lambda fragment, ttft: self.signals.delta.emit(fragment, ttft),
                tool_result=tool_result,
            )
            self.signals.finished.emit({
                "message": result,
                "proposal": proposal,
                "proposal_error": proposal_error,
                "tool_result": tool_result,
                "executed_action": executed_action,
            })
        except Exception as exc:
            if proposal is not None:
                try:
                    self.runtime.agent.reject(proposal.proposal_id)
                except Exception:
                    pass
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


class _ClaimExtractionWorker(QRunnable):
    def __init__(self, runtime: NeuroCore, source_text: str, message_id: str | None = None) -> None:
        super().__init__()
        self.runtime = runtime
        self.source_text = source_text
        self.message_id = message_id
        self.signals = _ChatSignals()

    def run(self) -> None:
        try:
            candidates = self.runtime.memory_intake.extract_with_chronicle(self.source_text, message_id=self.message_id)
            self.signals.finished.emit(candidates)
        except Exception as exc:
            self.signals.failed.emit(f"{type(exc).__name__}: {exc}")


class _PlanProposalWorker(QRunnable):
    def __init__(self, runtime: NeuroCore, intent: str) -> None:
        super().__init__()
        self.runtime = runtime
        self.intent = intent
        self.signals = _ChatSignals()

    def run(self) -> None:
        try:
            self.signals.finished.emit(self.runtime.execution_plans.propose_with_chronicle(self.intent))
        except Exception as exc:
            self.signals.failed.emit(f"{type(exc).__name__}: {exc}")


class _PlanStepWorker(QRunnable):
    def __init__(self, runtime: NeuroCore, plan_id: str, step_id: str) -> None:
        super().__init__()
        self.runtime = runtime
        self.plan_id = plan_id
        self.step_id = step_id
        self.signals = _ChatSignals()

    def run(self) -> None:
        try:
            result = self.runtime.execution_plans.execute_step(self.plan_id, self.step_id)
            self.signals.finished.emit(result)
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
        self._active_plan_id: str | None = None
        self._build_ui()
        self._restore_active_plan()
        self._render_history()
        self._update_controls()
        self._autonomy_timer = QTimer(self)
        self._autonomy_timer.setInterval(500)
        self._autonomy_timer.timeout.connect(self._refresh_autonomy_state)
        self._autonomy_timer.start()

    def _restore_active_plan(self) -> None:
        if not self.runtime.operation_ledger.available:
            return
        try:
            plans = self.runtime.operation_ledger.list_plans(limit=100)
            current = next(
                (plan for plan in plans if plan["status"] in {"draft", "active", "paused"}),
                None,
            )
            if current is not None:
                self._active_plan_id = current["plan_id"]
                self.status.setText(
                    f"Восстановлен план операций · {current['plan_id']} · {current['status']}"
                )
        except Exception as exc:
            self.status.setText(f"Не удалось восстановить план операций: {type(exc).__name__}: {exc}")

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        self.status = QLabel("Чат с Хроникой. История диалога отделена от долговременной памяти.")
        self.status.setWordWrap(True)
        root.addWidget(self.status)
        permissions = QGroupBox("Автономные полномочия Хроники")
        permission_layout = QVBoxLayout(permissions)
        permission_note = QLabel(
            "Автоматизация по умолчанию выключена. Включённые разрешения сохраняются в SQLite до их отзыва пользователем; "
            "сама автономная сессия после перезапуска не возобновляется. "
            "Пункты «Только с подтверждением» намеренно заблокированы защитной политикой; "
            "действия вне allowlist запрещены и не могут быть включены. "
            "Это не ошибка переключателя. Модель не может выдавать разрешения самой себе."
        )
        permission_note.setWordWrap(True)
        permission_layout.addWidget(permission_note)
        self.permission_checks = {}
        for action_type, label in sorted(self.runtime.agent.ACTION_LABELS.items()):
            policy = self.runtime.agent.permission_policy(action_type)
            if policy["mode"] == "always_confirm":
                checkbox = QCheckBox(f"Только с подтверждением: {label.lower()}")
                checkbox.setChecked(False)
                checkbox.setEnabled(False)
                checkbox.setToolTip(str(policy["reason"]))
            elif policy["mode"] == "read_only":
                checkbox = QCheckBox(f"Только чтение · автоматически: {label.lower()}")
                checkbox.setChecked(True)
                checkbox.setEnabled(False)
                checkbox.setToolTip(str(policy["reason"]))
            else:
                checkbox = QCheckBox(f"Автоматически: {label.lower()}")
                checkbox.setChecked(bool(policy["enabled"]))
                checkbox.setToolTip(str(policy["reason"]))
                checkbox.toggled.connect(
                    lambda enabled, kind=action_type: self.runtime.agent.set_auto_allowed(kind, enabled)
                )
            if action_type == "concept.add_alias":
                checkbox.setToolTip(
                    "Разрешено включить по желанию пользователя. Добавление псевдонима будет выполняться автоматически только после явного включения."
                )
            self.permission_checks[action_type] = checkbox
            permission_layout.addWidget(checkbox)
        permission_scroll = QScrollArea()
        permission_scroll.setWidgetResizable(True)
        permission_scroll.setMaximumHeight(190)
        permission_scroll.setWidget(permissions)
        root.addWidget(permission_scroll)
        self.transcript = QPlainTextEdit()
        self.transcript.setReadOnly(True)
        self.transcript.setMaximumBlockCount(3000)
        self.transcript.setPlaceholderText("Подключи Хронику на вкладке «Когнитивный цикл», затем начни диалог.")
        root.addWidget(self.transcript, 1)
        self.input = QPlainTextEdit()
        self.input.setPlaceholderText("Сообщение Хронике…")
        self.input.setMaximumHeight(110)
        root.addWidget(self.input)
        controls_widget = QWidget()
        controls = QHBoxLayout(controls_widget)
        controls.setContentsMargins(2, 2, 2, 2)
        self.send_button = QPushButton("Отправить")
        self.propose_button = QPushButton("Предложить действие")
        self.autonomous_button = QPushButton("Самостоятельный ход")
        self.candidates_button = QPushButton("Кандидаты памяти")
        self.extract_claims_button = QPushButton("Извлечь утверждения")
        self.plan_button = QPushButton("Предложить план")
        self.start_autonomy_button = QPushButton("Начать автономную работу")
        self.resume_autonomy_button = QPushButton("Возобновить автономию")
        self.stop_autonomy_button = QPushButton("Стоп автономии")
        self.continue_plan_button = QPushButton("Продолжить план")
        self.cancel_plan_button = QPushButton("Отменить план")
        self.reconcile_button = QPushButton("Сверить прерванный шаг")
        self.cancel_button = QPushButton("Стоп")
        self.clear_button = QPushButton("Очистить диалог")
        controls.addWidget(self.send_button)
        controls.addWidget(self.propose_button)
        controls.addWidget(self.autonomous_button)
        controls.addWidget(self.candidates_button)
        controls.addWidget(self.extract_claims_button)
        controls.addWidget(self.plan_button)
        controls.addWidget(self.start_autonomy_button)
        controls.addWidget(self.resume_autonomy_button)
        controls.addWidget(self.stop_autonomy_button)
        controls.addWidget(self.continue_plan_button)
        controls.addWidget(self.cancel_plan_button)
        controls.addWidget(self.reconcile_button)
        controls.addWidget(self.cancel_button)
        controls.addStretch(1)
        controls.addWidget(self.clear_button)
        controls_scroll = QScrollArea()
        controls_scroll.setWidgetResizable(True)
        controls_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        controls_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        controls_scroll.setMaximumHeight(58)
        controls_scroll.setWidget(controls_widget)
        root.addWidget(controls_scroll)
        self.send_button.clicked.connect(self.send_message)
        self.propose_button.clicked.connect(self.propose_action)
        self.autonomous_button.clicked.connect(self.autonomous_step)
        self.candidates_button.clicked.connect(self.review_memory_candidates)
        self.extract_claims_button.clicked.connect(self.extract_claims)
        self.plan_button.clicked.connect(self.propose_plan)
        self.start_autonomy_button.clicked.connect(self.start_autonomy)
        self.resume_autonomy_button.clicked.connect(self.resume_autonomy)
        self.stop_autonomy_button.clicked.connect(self.stop_autonomy)
        self.continue_plan_button.clicked.connect(self.continue_plan)
        self.cancel_plan_button.clicked.connect(self.cancel_plan)
        self.reconcile_button.clicked.connect(self.reconcile_interrupted)
        self.cancel_button.clicked.connect(self.cancel_request)
        self.clear_button.clicked.connect(self.clear_dialog)
        self.cancel_button.setEnabled(False)
        self.propose_button.setEnabled(False)
        self.autonomous_button.setEnabled(False)
        self.continue_plan_button.setEnabled(False)
        self.start_autonomy_button.setEnabled(False)
        self.resume_autonomy_button.setEnabled(False)
        self.stop_autonomy_button.setEnabled(False)
        self.cancel_plan_button.setEnabled(False)
        self.reconcile_button.setEnabled(False)

    def start_autonomy(self) -> None:
        if self._busy or self.runtime.autonomy_scheduler.is_active:
            return
        intent = self.input.toPlainText().strip()
        if not intent:
            self.status.setText("Опиши цель или работу, которую Хроника должна выполнить автономно.")
            return
        try:
            session_id = self.runtime.autonomy_scheduler.start(intent)
            self.input.clear()
            self.status.setText(
                f"Автономная сессия запущена · {session_id}. "
                "Хроника подготовит план и выполнит только разрешённые действия с проверяемым результатом."
            )
            self._update_controls()
        except Exception as exc:
            self.status.setText(f"Не удалось запустить автономную сессию: {type(exc).__name__}: {exc}")

    def resume_autonomy(self) -> None:
        if self._busy or self.runtime.autonomy_scheduler.is_active or not self._active_plan_id:
            return
        try:
            session_id = self.runtime.autonomy_scheduler.resume(self._active_plan_id)
            self.status.setText(f"Автономное выполнение возобновлено · {session_id}.")
            self._update_controls()
        except Exception as exc:
            self.status.setText(f"Не удалось возобновить автономию: {type(exc).__name__}: {exc}")

    def stop_autonomy(self) -> None:
        self.runtime.autonomy_scheduler.request_stop()
        self.status.setText("Остановка автономной работы запрошена; текущее действие завершится до остановки.")
        self._update_controls()

    def _refresh_autonomy_state(self) -> None:
        snapshot = self.runtime.autonomy_scheduler.snapshot()
        if snapshot.get("plan_id"):
            self._active_plan_id = snapshot["plan_id"]
        state = snapshot.get("state")
        if state in {"starting", "running", "stopping"} and not self._busy:
            self.status.setText(
                f"Автономная работа: {state} · шагов выполнено "
                f"{snapshot['steps_executed']}/{snapshot['max_steps']} · "
                f"{snapshot['elapsed_seconds']:.0f}/{snapshot['max_session_seconds']:.0f} сек."
            )
        elif state == "paused" and snapshot.get("pause_reason") and not self._busy:
            self.status.setText(
                f"Автономная работа приостановлена: {snapshot['pause_reason']}. "
                "Проверь разрешения действий или подтверди требующий согласия шаг."
            )
        elif state == "completed" and not self._busy:
            self.status.setText(
                f"Автономная работа завершена. Проверенных шагов: {snapshot['steps_executed']}."
            )
        elif state == "failed" and not self._busy:
            self.status.setText(f"Автономная работа завершилась ошибкой: {snapshot.get('last_error') or 'неизвестная ошибка'}")
        elif state == "stopped" and snapshot.get("pause_reason") == "user_stop" and not self._busy:
            self.status.setText("Автономная работа остановлена.")
        self._update_controls()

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

    def extract_claims(self) -> None:
        if self._busy:
            return
        if self.input.toPlainText().strip():
            self.status.setText("Сначала отправь сообщение Хронике, чтобы у извлекаемых утверждений был сохранённый источник.")
            return
        last_user_message = next(
            (item for item in reversed(self.runtime.conversation.history()) if item.role == "user"),
            None,
        )
        source_text = last_user_message.content if last_user_message else ""
        source_message_id = last_user_message.message_id if last_user_message else None
        if not source_text:
            self.status.setText("Введи сообщение или сначала отправь его Хронике.")
            return
        if not self.runtime.chronicle_connected:
            self.status.setText("Сначала подключи Хронику.")
            return
        self._busy = True
        self._active_kind = "claim_extraction"
        self.status.setText(
            "Хроника проверяет исходный текст и формирует кандидаты памяти. "
            "Ни одно воспоминание не будет сохранено без отдельного принятия."
        )
        self._update_controls()
        worker = _ClaimExtractionWorker(self.runtime, source_text, source_message_id)
        worker.setAutoDelete(False)
        worker.signals.finished.connect(self._on_claims_extracted)
        worker.signals.failed.connect(self._on_failed)
        self._worker = worker
        self.pool.start(worker)

    def _on_claims_extracted(self, candidates: object) -> None:
        self._worker = None
        self._busy = False
        self._active_kind = None
        self._update_controls()
        self.status.setText(f"Хроника подготовила кандидатов памяти: {len(candidates)}. Требуется проверка.")
        if candidates:
            self.review_memory_candidates()

    def review_memory_candidates(self) -> None:
        if self._busy:
            return
        try:
            candidates = self.runtime.memory_intake.list_pending(limit=100)
            if not candidates:
                QMessageBox.information(self, "Кандидаты памяти", "Нет ожидающих рассмотрения кандидатов.")
                return
            reviewed = 0
            for candidate in candidates:
                claim = candidate.structured_claim
                details = (
                    f"ID: {candidate.candidate_id}\n"
                    f"Тип: {candidate.memory_type}\n"
                    f"Содержание: {candidate.content}\n"
                    f"Утверждение: {claim.get('subject')} · {claim.get('predicate')} · {claim.get('object')}\n"
                    f"Время: {claim.get('temporal_relation')} / {claim.get('temporal_marker')}\n"
                    f"Полярность: {claim.get('polarity')}\n"
                    f"Уверенность извлечения: {claim.get('confidence')} (не вероятность истинности)\n"
                    f"Метод: {claim.get('extraction_method')}\n"
                    f"Источник: {candidate.source}\n"
                    f"Дубликаты: {', '.join(candidate.duplicate_memory_ids) or 'нет'}\n"
                    f"Возможные противоречия: {', '.join(candidate.possible_conflict_memory_ids) or 'нет'}\n"
                    f"Заменяет записи: {', '.join(candidate.supersedes_memory_ids) or 'нет'}\n\n"
                    "Принятие создаст долговременное воспоминание. Старые записи не удаляются."
                )
                dialog = QMessageBox(self)
                dialog.setWindowTitle("Рассмотрение кандидата памяти")
                dialog.setText(details)
                accept_button = dialog.addButton("Принять", QMessageBox.ButtonRole.AcceptRole)
                reject_button = dialog.addButton("Отклонить", QMessageBox.ButtonRole.DestructiveRole)
                defer_button = dialog.addButton("Отложить", QMessageBox.ButtonRole.ActionRole)
                cancel_button = dialog.addButton("Закрыть", QMessageBox.ButtonRole.RejectRole)
                dialog.exec()
                selected = dialog.clickedButton()
                if selected == cancel_button:
                    break
                if selected == accept_button:
                    decision = "accepted"
                elif selected == reject_button:
                    decision = "rejected"
                elif selected == defer_button:
                    decision = "deferred"
                else:
                    break
                self.runtime.memory_intake.review(
                    candidate.candidate_id, decision, actor="user:desktop_interface",
                )
                reviewed += 1
            self.status.setText(f"Рассмотрено кандидатов: {reviewed}. Решения записаны в аудит.")
        except Exception as exc:
            self.status.setText(f"Не удалось рассмотреть кандидаты: {type(exc).__name__}: {exc}")

    def propose_plan(self) -> None:
        request = self.input.toPlainText().strip()
        if not request:
            self.status.setText("Опиши результат, для которого Хроника должна подготовить план.")
            return
        if self._busy:
            return
        if not self.runtime.chronicle_connected:
            self.status.setText("Сначала подключи Хронику.")
            return
        history = self.runtime.conversation.history()
        dialogue = "\n".join(
            ("Пользователь: " if item.role == "user" else "Хроника: ") + item.content
            for item in history[-8:]
        )
        intent = (f"Контекст последнего диалога:\n{dialogue}\n\nНовая просьба пользователя:\n{request}")[-12000:]
        self._busy = True
        self._active_kind = "plan_proposal"
        self.status.setText("Хроника разрабатывает план. Ни один шаг не будет выполнен без отдельного подтверждения…")
        self._update_controls()
        worker = _PlanProposalWorker(self.runtime, intent)
        worker.setAutoDelete(False)
        worker.signals.finished.connect(self._on_plan_ready)
        worker.signals.failed.connect(self._on_failed)
        self._worker = worker
        self.pool.start(worker)

    def _on_plan_ready(self, plan: object) -> None:
        self._worker = None
        self._busy = False
        self._active_kind = None
        self._active_plan_id = plan["plan_id"]
        details = [
            f"План: {plan['intent']}",
            f"Ожидаемый результат: {plan['expected_outcome']}",
            "",
        ]
        for index, step in enumerate(plan["steps"], 1):
            details.append(
                f"{index}. {step['action_type']}\n"
                f"   {step['intent']}\n"
                f"   Эффект: {step['expected_effect']}\n"
                f"   Риск: {step['risk']}\n"
                f"   Аргументы: {step['arguments']}"
            )
        details.append("\nКаждый шаг будет отдельно подтверждаться. Начать?")
        answer = QMessageBox.question(
            self, "План Хроники", "\n".join(details),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer == QMessageBox.StandardButton.Yes:
            self.status.setText(f"План сохранён в журнале операций · {plan['plan_id']}")
            self._advance_plan()
        else:
            self.runtime.operation_ledger.cancel(plan["plan_id"])
            self._active_plan_id = None
            self.status.setText("План отклонён. Ни один шаг не выполнялся.")
        self._update_controls()

    def _advance_plan(self, *, explicit_resume: bool = False) -> None:
        if not self._active_plan_id or self._busy:
            return
        try:
            plan = self.runtime.operation_ledger.get_plan(self._active_plan_id)
            if plan["status"] == "completed":
                self.status.setText(f"План завершён · {plan['plan_id']}")
                self._update_controls()
                return
            if plan["status"] in {"cancelled", "failed"}:
                self.status.setText(f"План завершился: {plan['status']}")
                self._update_controls()
                return
            if plan["status"] == "paused":
                if not explicit_resume:
                    self.status.setText("План приостановлен. Нажми «Продолжить план», чтобы возобновить его.")
                    self._update_controls()
                    return
                self.runtime.operation_ledger.resume(plan["plan_id"])
                plan = self.runtime.operation_ledger.get_plan(self._active_plan_id)
            step_to_run = None
            for step in plan["steps"]:
                if step["status"] in {"succeeded", "skipped", "cancelled"}:
                    continue
                if step["status"] in {"failed", "interrupted", "running"}:
                    continue
                dependencies = step["dependencies"]
                if any(
                    next((item["status"] for item in plan["steps"] if item["step_id"] == dep), None) != "succeeded"
                    for dep in dependencies
                ):
                    continue
                step_to_run = step
                break
            if step_to_run is None:
                unresolved = [
                    item for item in plan["steps"]
                    if item["status"] in {"failed", "interrupted", "running"}
                ]
                if unresolved:
                    if plan["status"] != "paused":
                        self.runtime.operation_ledger.request_stop(plan["plan_id"])
                    self.status.setText(
                        "План требует сверки результата прерванного/неудачного шага. "
                        "Автоматический повтор запрещён; используй сверку шага или явную компенсацию."
                    )
                else:
                    self.status.setText("Нет доступных шагов для выполнения.")
                self._update_controls()
                return
            if step_to_run["status"] == "awaiting_approval":
                details = (
                    f"Шаг {step_to_run['position'] + 1}: {step_to_run['action_type']}\n"
                    f"Намерение: {step_to_run['intent']}\n"
                    f"Обоснование: {step_to_run['rationale']}\n"
                    f"Ожидаемый эффект: {step_to_run['expected_effect']}\n"
                    f"Риск: {step_to_run['risk']}\n\n"
                    "Подтвердить выполнение только этого шага?"
                )
                answer = QMessageBox.question(
                    self, "Подтверждение шага плана", details,
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.No,
                )
                if answer != QMessageBox.StandardButton.Yes:
                    self.runtime.operation_ledger.request_stop(plan["plan_id"])
                    self.status.setText("План приостановлен по решению пользователя.")
                    self._update_controls()
                    return
                self.runtime.execution_plans.approve_step(plan["plan_id"], step_to_run["step_id"])
            self._busy = True
            self._active_kind = "plan_step"
            self.status.setText(f"Выполняется шаг {step_to_run['position'] + 1} из {len(plan['steps'])}…")
            self._update_controls()
            worker = _PlanStepWorker(self.runtime, plan["plan_id"], step_to_run["step_id"])
            worker.setAutoDelete(False)
            worker.signals.finished.connect(self._on_plan_step_finished)
            worker.signals.failed.connect(self._on_plan_step_failed)
            self._worker = worker
            self.pool.start(worker)
        except Exception as exc:
            self.status.setText(f"Не удалось продолжить план: {type(exc).__name__}: {exc}")
            self._update_controls()

    def _on_plan_step_finished(self, plan: object) -> None:
        self._worker = None
        self._busy = False
        self._active_kind = None
        completed_steps = [
            item for item in plan["steps"]
            if item["status"] in {"succeeded", "failed"}
        ]
        last = completed_steps[-1] if completed_steps else plan["steps"][0]
        succeeded = [item for item in plan["steps"] if item["status"] == "succeeded"]
        verification = (last.get("result") or {}).get("outcome_verification", {})
        if last["status"] == "failed":
            self.status.setText(
                "Постусловие операции не подтверждено. План приостановлен. "
                f"Проверка: {verification.get('check', 'unknown')} · "
                f"{verification.get('error', 'сверь фактическое состояние или используй компенсацию')}."
            )
            self._update_controls()
            return
        if verification.get("status") == "unverified":
            self.status.setText(
                f"Шаг выполнен сервисом, но постусловие не проверено автоматически · "
                f"{len(succeeded)}/{len(plan['steps'])}. Следующий шаг потребует отдельного подтверждения."
            )
        else:
            self.status.setText(
                f"Шаг выполнен и проверен · {len(succeeded)}/{len(plan['steps'])}. "
                f"Результат: {last.get('result_id') or 'записан в журнал'}"
            )
        self._advance_plan()

    def _on_plan_step_failed(self, error: str) -> None:
        self._worker = None
        self._busy = False
        self._active_kind = None
        self.status.setText(
            f"Шаг плана не выполнен: {error}. План приостановлен; автоматического повтора не будет."
        )
        self._update_controls()

    def reconcile_interrupted(self) -> None:
        if not self._active_plan_id or self._busy:
            return
        try:
            plan = self.runtime.operation_ledger.get_plan(self._active_plan_id)
            step = next(item for item in plan["steps"] if item["status"] == "interrupted")
            answer = QMessageBox.question(
                self, "Сверка прерванного шага",
                f"Шаг {step['position'] + 1}: {step['action_type']}\n"
                "После аварийного завершения результат неизвестен. Ты проверил фактическое состояние?\n\n"
                "Да — операция точно выполнена. Нет — операция точно не выполнена.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel,
            )
            if answer == QMessageBox.StandardButton.Cancel:
                return
            result_id = None
            if answer == QMessageBox.StandardButton.Yes:
                result_id, ok = QInputDialog.getText(
                    self, "ID фактического результата",
                    "Введи реальный ID созданного/изменённого объекта:",
                )
                if not ok or not result_id.strip():
                    return
                resolution = "confirm_succeeded"
            else:
                resolution = "confirm_failed"
            note, ok = QInputDialog.getMultiLineText(
                self, "Основание сверки",
                "Опиши, что именно проверено:",
            )
            if not ok or not note.strip():
                return
            updated = self.runtime.operation_ledger.resolve_interrupted(
                plan["plan_id"], step["step_id"], resolution,
                actor="user:desktop_interface",
                observed_result_id=result_id.strip() if result_id else None,
                note=note,
            )
            self.status.setText(
                f"Результат шага сверён вручную: {updated['steps'][step['position']]['status']}. "
                "Автоматического повтора не было."
            )
            self._update_controls()
        except Exception as exc:
            self.status.setText(f"Не удалось сверить шаг: {type(exc).__name__}: {exc}")

    def continue_plan(self) -> None:
        self._advance_plan(explicit_resume=True)

    def cancel_plan(self) -> None:
        if not self._active_plan_id or self._busy:
            return
        answer = QMessageBox.question(
            self, "Отменить план",
            "Отменить оставшиеся шаги плана? Уже выполненные операции не будут автоматически отменены.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        try:
            self.runtime.operation_ledger.cancel(self._active_plan_id)
            self.status.setText("План отменён. Выполненные ранее операции сохранены.")
            self._active_plan_id = None
        except Exception as exc:
            self.status.setText(f"Не удалось отменить план: {type(exc).__name__}: {exc}")
        self._update_controls()

    def _on_delta(self, fragment: str, ttft_ms: object) -> None:
        cursor = self.transcript.textCursor()
        cursor.movePosition(cursor.MoveOperation.End)
        cursor.insertText(fragment)
        self.transcript.setTextCursor(cursor)
        if ttft_ms is not None:
            self.status.setText(f"Хроника отвечает · TTFT {ttft_ms} мс")

    def _on_finished(self, result: object) -> None:
        self._worker = None
        self._busy = False
        self._active_kind = None
        self._render_history()
        if isinstance(result, dict) and "message" in result:
            proposal = result.get("proposal")
            proposal_error = result.get("proposal_error")
            if proposal is not None:
                self.status.setText("Команда распознана. Хроника подготовила конкретное действие для исполнения.")
                self._update_controls()
                self._on_proposal_ready(proposal)
                return
            if proposal_error:
                self.status.setText(
                    "Ответ получен, но маршрутизация действия завершилась ошибкой: " + str(proposal_error)
                )
                self._update_controls()
                return
            executed_action = result.get("executed_action")
            if executed_action:
                self.status.setText(
                    f"Ответ получен с фактическим результатом инструмента: {executed_action}."
                )
                self._update_controls()
                return
        self.status.setText("Ответ получен. Изменения состояния выполняются только после подтверждения.")
        self._update_controls()

    def _on_failed(self, error: str) -> None:
        self._worker = None
        self._busy = False
        self._active_kind = None
        self.status.setText(f"Ошибка запроса: {error}")
        self.transcript.appendPlainText(f"\n[Запрос не завершён: {error}]")
        self._update_controls()

    def _update_controls(self) -> None:
        autonomy_active = self.runtime.autonomy_scheduler.is_active
        self.send_button.setEnabled(self.runtime.chronicle_connected and not self._busy and not autonomy_active)
        self.propose_button.setEnabled(self.runtime.chronicle_connected and not self._busy and not autonomy_active)
        self.autonomous_button.setEnabled(self.runtime.chronicle_connected and not self._busy and not autonomy_active)
        self.plan_button.setEnabled(self.runtime.chronicle_connected and not self._busy and not autonomy_active)
        self.start_autonomy_button.setEnabled(self.runtime.chronicle_connected and not self._busy and not autonomy_active)
        self.resume_autonomy_button.setEnabled(
            self.runtime.chronicle_connected and not self._busy and not autonomy_active
            and bool(self._active_plan_id)
            and self.runtime.autonomy_scheduler.snapshot()["state"] in {"paused", "stopped"}
        )
        self.stop_autonomy_button.setEnabled(autonomy_active)
        self.extract_claims_button.setEnabled(self.runtime.chronicle_connected and not self._busy and not autonomy_active)
        plan = self.runtime.operation_ledger.get_plan(self._active_plan_id) if self._active_plan_id and self.runtime.operation_ledger.available else None
        self.continue_plan_button.setEnabled(bool(plan and plan["status"] in {"draft", "active", "paused"} and not self._busy and not autonomy_active))
        self.cancel_plan_button.setEnabled(bool(plan and plan["status"] not in {"completed", "failed", "cancelled"} and not self._busy and not autonomy_active))
        self.reconcile_button.setEnabled(bool(plan and any(item["status"] == "interrupted" for item in plan["steps"]) and not self._busy and not autonomy_active))
        self.cancel_button.setEnabled(self._busy)
        self.clear_button.setEnabled(not self._busy)

    def cancel_request(self) -> None:
        if not self._busy:
            return
        self.status.setText("Запрошена остановка ответа Хроники…")
        if self._active_kind == "proposal":
            self.runtime.agent.cancel()
        elif self._active_kind == "plan_proposal":
            self.runtime.execution_plans.cancel_proposal()
        elif self._active_kind == "claim_extraction":
            self.runtime.memory_intake.cancel_extraction()
        elif self._active_kind == "plan_step":
            if self._active_plan_id:
                self.runtime.operation_ledger.request_stop(self._active_plan_id)
            self.status.setText("Остановка запрошена; текущий шаг завершится до перехода к следующему.")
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
            self._update_controls()
            if not connected:
                self.status.setText("Хроника отключена. Подключи её на вкладке «Когнитивный цикл».")

    def shutdown(self) -> bool:
        self.runtime.autonomy_scheduler.request_stop()
        if self._busy:
            if self._active_kind == "proposal":
                self.runtime.agent.cancel()
            elif self._active_kind == "plan_proposal":
                self.runtime.execution_plans.cancel_proposal()
            elif self._active_kind == "claim_extraction":
                self.runtime.memory_intake.cancel_extraction()
            elif self._active_kind == "plan_step":
                if self._active_plan_id:
                    self.runtime.operation_ledger.request_stop(self._active_plan_id)
            else:
                self.runtime.conversation.cancel()
        timeout_ms = 310000
        if not self.pool.waitForDone(timeout_ms):
            return False
        self._worker = None
        return True
