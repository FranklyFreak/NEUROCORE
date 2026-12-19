"""NEUROCORE command-line entry point."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


def default_data_dir() -> Path:
    if os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
        return base / "NEUROCORE"
    return Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share")) / "neurocore"


def main() -> int:
    parser = argparse.ArgumentParser(description="Фундамент когнитивной системы NEUROCORE")
    parser.add_argument("--data-dir", type=Path, default=default_data_dir(),
                        help="Папка базы SQLite и постоянных данных")
    parser.add_argument("--check", action="store_true", help="Инициализировать и проверить ядро без открытия интерфейса")
    args = parser.parse_args()

    from neurocore.core.runtime import NeuroCore
    runtime = NeuroCore(args.data_dir)
    try:
        if args.check:
            snapshot = runtime.graph.snapshot()
            print("Проверка ядра NEUROCORE: УСПЕШНО")
            print(f"База данных: {args.data_dir / 'neurocore.sqlite3'}")
            print(f"Зарегистрировано реальных компонентов: {len(snapshot.nodes)}")
            print(f"Объявлено связей-зависимостей: {len(snapshot.edges)}")
            print(f"Записей памяти: {len(runtime.memory.list(limit=100000))}")
            print(f"Связей памяти: {len(runtime.memory.links())}")
            print(f"Зарегистрировано понятий: {len(runtime.knowledge.list_concepts(limit=100000))}")
            print(f"Типизированных отношений понятий: {len(runtime.knowledge.relations())}")
            print(f"Связей воспоминание–понятие: {len(runtime.knowledge.memory_links())}")
            semantic_status = runtime.semantic_memory.status()
            print(f"Векторов семантической памяти: {semantic_status['current_vectors']}")
            print(f"Ожидают индексации: {semantic_status['pending_vectors']}")
            print(f"Кандидатов в знания: {len(runtime.consolidation.list_candidates())}")
            print(f"Возможных связей кандидатов: {len(runtime.consolidation.relations())}")
            print(f"Контекстов рабочей памяти: {len(runtime.working_memory.list_contexts())}")
            print(f"Активных элементов рабочей памяти: {sum(len(runtime.working_memory.list_items(c.context_id, 'active')) for c in runtime.working_memory.list_contexts())}")
            print(f"Запросов маршрутизации: {len(runtime.store.working_routes())}")
            print(f"Embedding-модель: {semantic_status['model_name']}")
            print(f"Хроника: {'подключена' if runtime.chronicle_connected else 'отключена'}")
            print(f"Когнитивный цикл: {runtime.cognitive_cycle.snapshot()['state']}")
            from neurocore.visualization.ru import area
            print("Области: " + ", ".join(area(value) for value in snapshot.areas))
            return 0

        try:
            from PySide6.QtWidgets import QApplication
            from neurocore.visualization.main_window import MainWindow
        except ImportError as exc:
            print(f"Не найдены зависимости графического интерфейса: {exc}", file=sys.stderr)
            print("Установите их командой: python -m pip install -e .", file=sys.stderr)
            return 2

        app = QApplication(sys.argv)
        window = MainWindow(runtime)
        window.show()
        return app.exec()
    finally:
        runtime.close()


if __name__ == "__main__":
    raise SystemExit(main())
