"""Explicit Chronicle connection and controlled cognitive-cycle controls."""
from __future__ import annotations

from pathlib import Path

from collections.abc import Callable

from PySide6.QtCore import QObject, QRunnable, QThreadPool, QTimer, Signal
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QFormLayout, QGroupBox, QHBoxLayout, QLabel,
    QLineEdit, QListWidget, QListWidgetItem, QPushButton, QPlainTextEdit,
    QVBoxLayout, QWidget, QMessageBox, QFileDialog, QInputDialog,
)

from neurocore.core.runtime import NeuroCore
from neurocore.visualization import ru


class _WorkerSignals(QObject):
    finished = Signal(int, object)
    failed = Signal(int, str)


class _Worker(QRunnable):
    def __init__(self, worker_id: int, callback: Callable[[], object]) -> None:
        super().__init__()
        self.worker_id = worker_id
        self.callback = callback
        self.signals = _WorkerSignals()

    def run(self) -> None:
        try:
            self.signals.finished.emit(self.worker_id, self.callback())
        except Exception as exc:
            self.signals.failed.emit(self.worker_id, f"{type(exc).__name__}: {exc}")


class CognitiveCycleTab(QWidget):
    """The UI is a control/observation surface; Runtime owns all cycle state."""

    def __init__(self, runtime: NeuroCore) -> None:
        super().__init__()
        self.runtime = runtime
        self.pool = QThreadPool(self)
        self._workers: dict[int, tuple[_Worker, Callable[[object], None]]] = {}
        self._worker_sequence = 0
        self._busy = False
        self._last_output_cycle: str | None = None
        self._last_stream_text = ""
        self._history_ids: tuple[str, ...] = ()
        self._build_ui()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.refresh)
        self.timer.start(1000)
        self.refresh()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        connection = QGroupBox("Локальная модель Хроника")
        form = QFormLayout(connection)
        self.endpoint_input = QLineEdit(self.runtime.ollama_endpoint)
        self.model_combo = QComboBox()
        self.model_combo.setEditable(False)
        self.allow_lan_checkbox = QCheckBox("Разрешить доверенный частный LAN-адрес")
        self.no_thinking_checkbox = QCheckBox("Отключить thinking (think=false)")
        self.no_thinking_checkbox.setChecked(True)
        form.addRow("Ollama endpoint:", self.endpoint_input)
        form.addRow("Модель:", self.model_combo)
        form.addRow("", self.allow_lan_checkbox)
        form.addRow("Режим модели:", self.no_thinking_checkbox)
        connection_buttons = QHBoxLayout()
        self.discover_button = QPushButton("Найти локальные модели")
        self.connect_button = QPushButton("Подключить")
        self.disconnect_button = QPushButton("Отключить")
        connection_buttons.addWidget(self.discover_button)
        connection_buttons.addWidget(self.connect_button)
        connection_buttons.addWidget(self.disconnect_button)
        form.addRow(connection_buttons)
        self.connection_status = QLabel("Модель не подключена. Сетевые запросы выполняются только по кнопке.")
        form.addRow(self.connection_status)
        root.addWidget(connection)

        controls = QGroupBox("Когнитивный цикл")
        control_layout = QVBoxLayout(controls)
        self.state_label = QLabel("Состояние: остановлен")
        control_layout.addWidget(self.state_label)
        buttons = QHBoxLayout()
        self.once_button = QPushButton("Один цикл")
        self.start_button = QPushButton("Старт")
        self.pause_button = QPushButton("Пауза")
        self.resume_button = QPushButton("Продолжить")
        self.stop_button = QPushButton("Стоп")
        for button in (
            self.once_button, self.start_button, self.pause_button,
            self.resume_button, self.stop_button,
        ):
            buttons.addWidget(button)
        control_layout.addLayout(buttons)
        root.addWidget(controls)

        heartbeat_group = QGroupBox("Автономное сердце (Heartbeat)")
        heartbeat_layout = QVBoxLayout(heartbeat_group)
        self.heartbeat_status = QLabel("Heartbeat выключен. Автономный запуск не выполняется.")
        self.heartbeat_status.setWordWrap(True)
        heartbeat_layout.addWidget(self.heartbeat_status)
        heartbeat_form = QFormLayout()
        self.heartbeat_threshold = QDoubleSpinBox()
        self.heartbeat_threshold.setRange(5.0, 3600.0)
        self.heartbeat_threshold.setDecimals(0)
        self.heartbeat_threshold.setSuffix(" с")
        self.heartbeat_threshold.setValue(300.0)
        heartbeat_form.addRow("Порог бездействия:", self.heartbeat_threshold)
        heartbeat_layout.addLayout(heartbeat_form)
        heartbeat_buttons = QHBoxLayout()
        self.heartbeat_enable_button = QPushButton("Включить Heartbeat")
        self.heartbeat_disable_button = QPushButton("Выключить Heartbeat")
        heartbeat_buttons.addWidget(self.heartbeat_enable_button)
        heartbeat_buttons.addWidget(self.heartbeat_disable_button)
        heartbeat_layout.addLayout(heartbeat_buttons)
        heartbeat_layout.addWidget(QLabel(
            "Запускается не более одного заранее подтверждённого плана за период бездействия. "
            "Heartbeat не создаёт цели и не выдаёт разрешения. После перезапуска выключен."
        ))
        root.addWidget(heartbeat_group)

        persona_group = QGroupBox("Личность Хроники")
        persona_layout = QVBoxLayout(persona_group)
        self.persona_editor = QPlainTextEdit()
        self.persona_editor.setPlainText(self.runtime.persona.profile_text)
        self.persona_editor.setMaximumHeight(120)
        persona_layout.addWidget(self.persona_editor)
        self.persona_path_label = QLabel(f"Файл: {self.runtime.persona.path}")
        self.persona_path_label.setWordWrap(True)
        persona_layout.addWidget(self.persona_path_label)
        persona_buttons = QHBoxLayout()
        self.persona_save_button = QPushButton("Сохранить профиль")
        self.persona_reload_button = QPushButton("Перечитать с диска")
        persona_buttons.addWidget(self.persona_save_button)
        persona_buttons.addWidget(self.persona_reload_button)
        persona_layout.addLayout(persona_buttons)
        self.persona_status = QLabel("Профиль отделён от долговременной памяти и разрешений.")
        self.persona_status.setWordWrap(True)
        persona_layout.addWidget(self.persona_status)
        root.addWidget(persona_group)

        workspace_group = QGroupBox("Рабочая зона Хроники")
        workspace_layout = QVBoxLayout(workspace_group)
        self.workspace_root_label = QLabel(f"Текущая папка: {self.runtime.workspace.root}")
        self.workspace_root_label.setWordWrap(True)
        workspace_layout.addWidget(self.workspace_root_label)
        self.workspace_select_button = QPushButton("Выбрать рабочую папку…")
        workspace_layout.addWidget(self.workspace_select_button)
        workspace_layout.addWidget(QLabel(
            "Доступ ограничен выбранной папкой и текстовыми форматами из allowlist. "
            "Секретные файлы, ссылки наружу, shell и исполнение кода недоступны."
        ))
        root.addWidget(workspace_group)

        backup_group = QGroupBox("Резервное копирование проектов")
        backup_layout = QVBoxLayout(backup_group)
        self.backup_project_list = QListWidget()
        self.backup_project_list.setMaximumHeight(100)
        backup_layout.addWidget(self.backup_project_list)
        backup_buttons = QHBoxLayout()
        self.backup_register_button = QPushButton("Добавить проект…")
        self.backup_create_button = QPushButton("Создать и проверить backup")
        backup_buttons.addWidget(self.backup_register_button)
        backup_buttons.addWidget(self.backup_create_button)
        backup_layout.addLayout(backup_buttons)
        backup_layout.addWidget(QLabel("Доступные архивы"))
        self.backup_archive_list = QListWidget()
        self.backup_archive_list.setMaximumHeight(90)
        backup_layout.addWidget(self.backup_archive_list)
        self.backup_restore_button = QPushButton("Восстановить в новую папку…")
        backup_layout.addWidget(self.backup_restore_button)
        self.backup_status = QLabel("Резервируются только явно зарегистрированные проекты; секреты и зависимости исключаются.")
        self.backup_status.setWordWrap(True)
        backup_layout.addWidget(self.backup_status)
        root.addWidget(backup_group)
        self.refresh_backup_projects()

        output_group = QGroupBox("Последнее наблюдение модели")
        output_layout = QVBoxLayout(output_group)
        self.ttft_label = QLabel("TTFT: ещё не измерялось")
        output_layout.addWidget(self.ttft_label)
        self.output = QPlainTextEdit()
        self.output.setReadOnly(True)
        self.output.setPlaceholderText("Здесь появится только реальный ответ Хроники после запуска цикла.")
        output_layout.addWidget(self.output)
        root.addWidget(output_group, 2)

        history_group = QGroupBox("Журнал реальных циклов")
        history_layout = QVBoxLayout(history_group)
        self.history_list = QListWidget()
        history_layout.addWidget(self.history_list)
        self.clear_history_button = QPushButton("Очистить журнал циклов")
        history_layout.addWidget(self.clear_history_button)
        root.addWidget(history_group, 2)

        self.discover_button.clicked.connect(self.discover_models)
        self.connect_button.clicked.connect(self.connect_model)
        self.disconnect_button.clicked.connect(self.disconnect_model)
        self.once_button.clicked.connect(self.run_once)
        self.start_button.clicked.connect(self.start_cycle)
        self.pause_button.clicked.connect(self.pause_cycle)
        self.resume_button.clicked.connect(self.resume_cycle)
        self.stop_button.clicked.connect(self.stop_cycle)
        self.clear_history_button.clicked.connect(self.clear_history)
        self.heartbeat_enable_button.clicked.connect(self.enable_heartbeat)
        self.heartbeat_disable_button.clicked.connect(self.disable_heartbeat)
        self.persona_save_button.clicked.connect(self.save_persona)
        self.persona_reload_button.clicked.connect(self.reload_persona)
        self.workspace_select_button.clicked.connect(self.select_workspace_root)
        self.backup_register_button.clicked.connect(self.register_backup_project)
        self.backup_create_button.clicked.connect(self.create_project_backup)
        self.backup_restore_button.clicked.connect(self.restore_project_backup)

    def refresh_backup_projects(self) -> None:
        self.backup_project_list.clear()
        for project in self.runtime.project_backups.list_projects():
            item = QListWidgetItem(f"{project['name']} — {project['root']}")
            item.setData(Qt.ItemDataRole.UserRole, project["name"])
            self.backup_project_list.addItem(item)
        self.backup_create_button.setEnabled(self.backup_project_list.count() > 0)
        self.backup_archive_list.clear()
        for backup in self.runtime.project_backups.list_backups():
            item = QListWidgetItem(
                f"{backup['backup_name']} · {backup['size_bytes']} байт"
            )
            item.setData(Qt.ItemDataRole.UserRole, backup["backup_name"])
            self.backup_archive_list.addItem(item)
        self.backup_restore_button.setEnabled(self.backup_archive_list.count() > 0)

    def restore_project_backup(self) -> None:
        item = self.backup_archive_list.currentItem()
        if item is None:
            return
        backup_name = item.data(Qt.ItemDataRole.UserRole)
        parent = QFileDialog.getExistingDirectory(
            self, "Выбрать родительскую папку для восстановления",
        )
        if not parent:
            return
        folder_name, accepted = QInputDialog.getText(
            self, "Имя новой папки", "Восстановить проект в новую папку (она не должна существовать):",
        )
        if not accepted or not folder_name.strip():
            return
        destination = Path(parent) / folder_name.strip()
        answer = QMessageBox.question(
            self, "Подтвердить восстановление",
            f"Проверить архив и восстановить его в новую папку?\n\n{destination}\n\n"
            "Существующие папки и файлы не перезаписываются.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        try:
            result = self.runtime.project_backups.restore_backup(
                backup_name, destination,
            )
            self.backup_status.setText(
                f"Восстановлено: {result['destination']} · "
                f"{result['file_count']} файлов"
            )
        except Exception as exc:
            self.backup_status.setText(
                f"Не удалось восстановить backup: {type(exc).__name__}: {exc}"
            )

    def register_backup_project(self) -> None:
        if self.runtime.autonomy_scheduler.is_active or self.runtime.agent.is_busy:
            self.backup_status.setText("Сначала останови текущую автономную или агентную операцию.")
            return
        selected = QFileDialog.getExistingDirectory(
            self, "Выбрать корень проекта для резервного копирования",
        )
        if not selected:
            return
        name, accepted = QInputDialog.getText(
            self, "Имя проекта", "Короткое имя проекта (латиница, цифры, точка, дефис, подчёркивание):",
        )
        if not accepted:
            return
        try:
            project = self.runtime.project_backups.register_project(name.strip(), selected)
            self.backup_status.setText(f"Проект зарегистрирован: {project['name']}")
            self.refresh_backup_projects()
        except Exception as exc:
            self.backup_status.setText(f"Не удалось зарегистрировать проект: {type(exc).__name__}: {exc}")

    def create_project_backup(self) -> None:
        item = self.backup_project_list.currentItem()
        if item is None:
            return
        name = item.data(Qt.ItemDataRole.UserRole)
        answer = QMessageBox.question(
            self, "Создать резервную копию",
            f"Создать и проверить ZIP-копию проекта «{name}»?\\n\\n"
            "Из архива исключаются известные секретные файлы (.env, ключи/сертификаты), .git, виртуальные окружения и зависимости. Проверь конфигурационные файлы на токены вручную.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        try:
            result = self.runtime.project_backups.backup_project(name)
            verification = self.runtime.project_backups.verify_backup(result["backup_name"])
            self.backup_status.setText(
                f"Backup создан и проверен: {result['backup_name']} · "
                f"{result['file_count']} файлов · {result['total_size_bytes']} байт · "
                f"проверка: {verification['status']}"
            )
        except Exception as exc:
            self.backup_status.setText(f"Ошибка резервного копирования: {type(exc).__name__}: {exc}")

    def select_workspace_root(self) -> None:
        if self.runtime.autonomy_scheduler.is_active or self.runtime.agent.is_busy:
            self.persona_status.setText("Сначала останови текущую автономную или агентную операцию.")
            return
        selected = QFileDialog.getExistingDirectory(
            self, "Выбрать ограниченную рабочую папку", str(self.runtime.workspace.root),
        )
        if not selected:
            return
        answer = QMessageBox.question(
            self,
            "Подтвердить рабочую папку",
            "Хроника получит доступ только к разрешённым текстовым файлам внутри этой папки. "
            "Произвольное выполнение кода и доступ за пределы папки не предоставляются.\n\n"
            f"{selected}\n\nПродолжить?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        try:
            root = self.runtime.workspace.configure_root(selected)
            self.workspace_root_label.setText(f"Текущая папка: {root}")
            self.persona_status.setText("Рабочая папка сохранена.")
        except Exception as exc:
            self.persona_status.setText(f"Не удалось изменить рабочую папку: {type(exc).__name__}: {exc}")
        self.refresh()

    def save_persona(self) -> None:
        try:
            self.runtime.persona.update(self.persona_editor.toPlainText())
            self.persona_status.setText("Профиль сохранён и применён к диалогу и когнитивной модели.")
        except Exception as exc:
            self.persona_status.setText(f"Не удалось сохранить профиль: {type(exc).__name__}: {exc}")
        self.refresh()

    def reload_persona(self) -> None:
        try:
            profile = self.runtime.persona.reload()
            self.persona_editor.setPlainText(profile)
            self.persona_status.setText("Профиль перечитан с диска и применён.")
        except Exception as exc:
            self.persona_status.setText(f"Не удалось перечитать профиль: {type(exc).__name__}: {exc}")
        self.refresh()

    def enable_heartbeat(self) -> None:
        answer = QMessageBox.question(
            self,
            "Включение автономного сердца",
            "Разрешить Heartbeat запускать один заранее подтверждённый план после периода бездействия?\n\n"
            "Неподтверждённые шаги не запускаются. Автозапуск после перезапуска приложения выключен.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        try:
            self.runtime.heartbeat.enable(
                idle_threshold_seconds=self.heartbeat_threshold.value(),
            )
            self.connection_status.setText("Heartbeat включён. Автономность ограничена подтверждёнными планами.")
        except Exception as exc:
            self.connection_status.setText(f"Не удалось включить Heartbeat: {type(exc).__name__}: {exc}")
        self.refresh()

    def disable_heartbeat(self) -> None:
        self.runtime.heartbeat.disable(reason="user_disabled")
        self.connection_status.setText("Heartbeat выключен.")
        self.refresh()

    def _run_async(self, callback: Callable[[], object], on_success: Callable[[object], None]) -> None:
        if self._busy:
            return
        self._busy = True
        self.connection_status.setText("Выполняется операция с Ollama…")
        self.connection_status.setToolTip("")
        self._worker_sequence += 1
        worker_id = self._worker_sequence
        worker = _Worker(worker_id, callback)
        # Keep the QRunnable alive until its queued GUI-thread completion handler runs.
        worker.setAutoDelete(False)
        self._workers[worker_id] = (worker, on_success)
        # Bound QObject slots ensure queued delivery back to the GUI thread.
        worker.signals.finished.connect(self._on_worker_finished)
        worker.signals.failed.connect(self._on_worker_failed)
        try:
            self.pool.start(worker)
        except Exception as exc:
            self._workers.pop(worker_id, None)
            self._busy = False
            self._show_connection_error(f"{type(exc).__name__}: {exc}")
        self.refresh()

    def _on_worker_finished(self, worker_id: int, result: object) -> None:
        entry = self._workers.pop(worker_id, None)
        if entry is None:
            return
        _worker, on_success = entry
        try:
            on_success(result)
            self.connection_status.setStyleSheet("")
            self.connection_status.setToolTip("")
        except Exception as exc:
            self._show_connection_error(f"{type(exc).__name__}: {exc}")
        finally:
            self._busy = False
            self.refresh()

    def _on_worker_failed(self, worker_id: int, message: str) -> None:
        entry = self._workers.pop(worker_id, None)
        _worker = entry[0] if entry is not None else None
        self._busy = False
        self._show_connection_error(message)
        self.refresh()

    def _show_connection_error(self, message: str) -> None:
        detail = message.strip() or "Неизвестная ошибка"
        lowered = detail.lower()
        if "timed out" in lowered or "timeout" in lowered or "timedout" in lowered:
            summary = "Ollama не ответила вовремя. Проверь, что сервер запущен и не занят."
        elif "connection refused" in lowered or "actively refused" in lowered:
            summary = "Не удалось подключиться к Ollama. Проверь адрес и состояние сервера."
        elif "model not found" in lowered or "configured model not found" in lowered:
            summary = "Указанная модель не найдена в локальном каталоге Ollama. Выполни поиск моделей ещё раз."
        elif "http 5" in lowered:
            summary = "Сервер Ollama сообщил о временной внутренней ошибке. Попробуй повторить подключение позже."
        elif "http " in lowered:
            summary = "Ollama отклонила запрос. Подробности доступны во всплывающей подсказке."
        else:
            summary = "Подключение к Ollama не выполнено. NEUROCORE остался в безопасном отключённом состоянии."
        self.connection_status.setText(summary)
        self.connection_status.setToolTip(detail)
        self.connection_status.setStyleSheet("color: #ff9b9b;")

    def discover_models(self) -> None:
        endpoint = self.endpoint_input.text().strip()
        allow_lan = self.allow_lan_checkbox.isChecked()

        def completed(models: object) -> None:
            self._busy = False
            self.model_combo.clear()
            for model in models:
                self.model_combo.addItem(str(model))
            self.connection_status.setText(
                f"Найдено локальных моделей: {len(models)}"
                if models else "Ollama доступна, но список моделей пуст."
            )
            self.connection_status.setStyleSheet("")
            self.connection_status.setToolTip("")
            self.refresh()

        self._run_async(
            lambda: self.runtime.discover_chronicle_models(endpoint, allow_lan=allow_lan),
            completed,
        )

    def connect_model(self) -> None:
        model = self.model_combo.currentText().strip()
        endpoint = self.endpoint_input.text().strip()
        allow_lan = self.allow_lan_checkbox.isChecked()
        think = False if self.no_thinking_checkbox.isChecked() else None
        if not model:
            self.connection_status.setText("Сначала найди и выбери установленную модель.")
            return

        def completed(health: object) -> None:
            self._busy = False
            self.connection_status.setText(
                f"Подключено: {health.provider} / {health.model} — {health.details}. Тайм-аут генерации: 300 с."
                + (" Запрошен режим think=false." if think is False else " Используется режим модели по умолчанию.")
            )
            self.connection_status.setStyleSheet("")
            self.connection_status.setToolTip("")
            self.refresh()

        self._run_async(
            lambda: self.runtime.connect_chronicle(
                model, endpoint, allow_lan=allow_lan, think=think,
            ),
            completed,
        )

    def disconnect_model(self) -> None:
        def completed(_result: object) -> None:
            self._busy = False
            self.connection_status.setText("Хроника отключена.")
            self.refresh()

        self._run_async(self.runtime.disconnect_chronicle, completed)

    def run_once(self) -> None:
        self._run_async(self.runtime.cognitive_cycle.run_once, self._cycle_finished)

    def _cycle_finished(self, result: object) -> None:
        self._busy = False
        if result.response_text:
            self.output.setPlainText(result.response_text)
            self.ttft_label.setText(f"TTFT: {result.ttft_ms} мс · генерация: {result.generation_duration_ms} мс · цикл: {result.duration_ms} мс")
        elif result.error:
            self.output.setPlainText(f"{result.status}: {result.error}")
        else:
            self.output.setPlainText(f"Результат цикла: {result.status}")
        self.refresh()

    def clear_history(self) -> None:
        snapshot = self.runtime.cognitive_cycle.snapshot()
        if snapshot["state"] != "stopped" or snapshot["in_flight"]:
            return
        answer = QMessageBox.question(
            self,
            "Очистка журнала когнитивных циклов",
            "Удалить записи только реальных когнитивных циклов (cognition.cycle.*)?\n\n"
            "Память, знания, цели, задачи, рабочий контекст и остальные события останутся нетронутыми.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        try:
            deleted = self.runtime.cognitive_cycle.clear_history()
            self._history_ids = ()
            self.history_list.clear()
            self.connection_status.setText(f"Журнал циклов очищен. Удалено записей: {deleted}.")
        except Exception as exc:
            detail = f"{type(exc).__name__}: {exc}"
            self.connection_status.setText(f"Не удалось очистить журнал циклов: {detail}")
            self.connection_status.setToolTip(detail)
        self.refresh()

    def start_cycle(self) -> None:
        try:
            self.runtime.cognitive_cycle.start()
            self.connection_status.setText(
                "Планировщик запущен: интервал 60 секунд, максимум 10 циклов за сессию."
            )
        except Exception as exc:
            self.connection_status.setText(f"Не удалось запустить цикл: {type(exc).__name__}: {exc}")
        self.refresh()

    def pause_cycle(self) -> None:
        try:
            self.runtime.cognitive_cycle.pause()
        except Exception as exc:
            self.connection_status.setText(f"Не удалось приостановить цикл: {exc}")
        self.refresh()

    def resume_cycle(self) -> None:
        try:
            self.runtime.cognitive_cycle.resume()
        except Exception as exc:
            self.connection_status.setText(f"Не удалось продолжить цикл: {exc}")
        self.refresh()

    def stop_cycle(self) -> None:
        self.runtime.cognitive_cycle.request_stop()
        self.connection_status.setText("Запрошена остановка; текущий запрос отменяется.")
        self.refresh()

    def refresh(self) -> None:
        snapshot = self.runtime.cognitive_cycle.snapshot()
        state = snapshot["state"]
        self.state_label.setText(
            f"Состояние: {state} · циклов в сессии: {snapshot['session_cycles']}/{snapshot['max_cycles']} "
            f"· интервал: {snapshot['interval_seconds']:.0f} с"
        )
        if snapshot["in_flight"]:
            ttft = snapshot.get("active_ttft_ms")
            self.ttft_label.setText(
                f"TTFT: {ttft} мс" if ttft is not None else "TTFT: ожидание первого токена…"
            )
            stream_text = snapshot.get("streaming_text", "")
            if stream_text != self._last_stream_text:
                self._last_stream_text = stream_text
                self.output.setPlainText(stream_text)
                cursor = self.output.textCursor()
                cursor.movePosition(cursor.MoveOperation.End)
                self.output.setTextCursor(cursor)
        connected = self.runtime.chronicle_connected
        interaction_busy = self.runtime.conversation.is_busy or self.runtime.agent.is_busy
        self.discover_button.setEnabled(not self._busy)
        self.connect_button.setEnabled(not self._busy and not interaction_busy and not connected and self.model_combo.count() > 0)
        self.disconnect_button.setEnabled(not self._busy and not interaction_busy and connected)
        self.no_thinking_checkbox.setEnabled(not self._busy and not connected)
        self.once_button.setEnabled(not self._busy and not interaction_busy and connected and state == "stopped")
        self.start_button.setEnabled(not self._busy and not interaction_busy and connected and state == "stopped")
        self.pause_button.setEnabled(state == "running")
        self.resume_button.setEnabled(state in {"paused", "pausing"})
        self.stop_button.setEnabled(state in {"running", "paused", "pausing", "stopping"})
        self.clear_history_button.setEnabled(not self._busy and state == "stopped" and not snapshot["in_flight"])

        heartbeat = self.runtime.heartbeat.snapshot()
        heartbeat_state = "включён" if heartbeat["enabled"] else "выключен"
        self.heartbeat_status.setText(
            f"Состояние: {heartbeat_state} · бездействие: {heartbeat['idle_seconds']:.0f} с / "
            f"{heartbeat['idle_threshold_seconds']:.0f} с · последний план: "
            f"{heartbeat['last_plan_id'] or 'нет'}"
            + (f" · ошибка: {heartbeat['last_error']}" if heartbeat["last_error"] else "")
        )
        self.heartbeat_enable_button.setEnabled(
            not heartbeat["enabled"] and not self._busy and connected
        )
        self.heartbeat_disable_button.setEnabled(heartbeat["enabled"])
        self.heartbeat_threshold.setEnabled(not heartbeat["enabled"])

        last_result = snapshot["last_result"]
        if last_result is not None and last_result.cycle_id != self._last_output_cycle:
            self._last_output_cycle = last_result.cycle_id
            if last_result.response_text:
                self.output.setPlainText(last_result.response_text)
                self._last_stream_text = last_result.response_text
                self.ttft_label.setText(f"TTFT: {last_result.ttft_ms} мс · генерация: {last_result.generation_duration_ms} мс · цикл: {last_result.duration_ms} мс")
            elif last_result.error:
                self.output.setPlainText(f"{last_result.status}: {last_result.error}")
            elif last_result.status != "skipped_no_context":
                self.output.setPlainText(f"Результат цикла: {last_result.status}")

        events = self.runtime.cognitive_cycle.history(30)
        event_ids = tuple(event["event_id"] for event in events)
        if event_ids != self._history_ids:
            self._history_ids = event_ids
            self.history_list.clear()
            for event in events:
                data = event.get("data") or {}
                detail = data.get("response_text") or data.get("error") or ""
                metrics = ""
                if "ttft_ms" in data:
                    metrics = f" · TTFT {data.get('ttft_ms')} мс · генерация {data.get('generation_duration_ms', 0)} мс · цикл {data.get('duration_ms', 0)} мс"
                if "think" in data:
                    thinking_label = "think=false (запрошен)" if data.get("think") is False else "по умолчанию" if data.get("think") is None else str(data.get("think"))
                    metrics += f" · thinking {thinking_label}"
                line = (
                    f"{event['occurred_at']} · "
                    f"{ru.event_type(event['event_type'])} · {event['message']}"
                )
                line += metrics
                if detail:
                    line += f" · {str(detail)[:180]}"
                self.history_list.addItem(QListWidgetItem(line))

    def shutdown(self) -> bool:
        self.timer.stop()
        self.runtime.cognitive_cycle.request_stop()
        timeout_ms = int((self.runtime.cognitive_cycle.stop_timeout_seconds + 5) * 1000)
        if not self.pool.waitForDone(timeout_ms):
            # Keep polling and the window alive while a worker still owns the Runtime.
            self.timer.start(1000)
            return False
        self._workers.clear()
        return True
