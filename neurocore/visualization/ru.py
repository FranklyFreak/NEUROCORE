"""Russian presentation strings for the NEUROCORE desktop interface.

Internal component IDs, event codes, database values and Python identifiers stay
language-neutral/stable. This module translates only what a person sees.
"""
from __future__ import annotations

AREAS = {
    "Core Runtime": "Ядро системы",
    "Graph Model": "Модель графа",
    "Persistence": "Хранение данных",
    "Memory System": "Система памяти",
    "Knowledge Model": "Модель знаний",
    "Semantic Memory": "Семантическая память",
    "Working Memory": "Рабочая память",
    "LLM Integration": "Интеграция языковой модели",
    "Cognition": "Когнитивный цикл",
}

COMPONENT_NAMES = {
    "Event Bus": "Шина событий",
    "Component Registry": "Реестр компонентов",
    "SQLite Store": "Хранилище SQLite",
    "Graph Service": "Служба графа",
    "NEUROCORE Runtime": "Среда выполнения NEUROCORE",
    "Memory Service": "Служба памяти",
    "Memory Graph Service": "Служба графа памяти",
    "Concept Service": "Служба понятий",
    "Concept Graph Service": "Служба графа понятий",
    "Local Embedding Provider": "Локальная embedding-модель",
    "SQLite Vector Index": "Векторный индекс SQLite",
    "Semantic Memory Service": "Служба семантической памяти",
    "Working Memory Service": "Служба рабочей памяти",
    "Ollama Provider": "Локальный провайдер Ollama",
    "Cognitive Context Builder": "Сборщик когнитивного контекста",
    "LLM Service": "Служба языковой модели",
    "Cognitive Cycle Service": "Служба когнитивного цикла",
}

COMPONENT_DESCRIPTIONS = {
    "Dispatches factual runtime events to subscribers.":
        "Передаёт фактические события работающей системы подписчикам.",
    "Registers real runtime components and declared dependencies.":
        "Регистрирует реальные компоненты системы и объявленные зависимости между ними.",
    "Persists component topology and runtime event history.":
        "Сохраняет структуру компонентов и историю событий системы.",
    "Projects registered components and dependencies into a graph.":
        "Преобразует зарегистрированные компоненты и их зависимости в граф.",
    "Composes services and owns the application lifecycle.":
        "Объединяет службы и управляет жизненным циклом приложения.",
    "Creates, retrieves and searches persisted memory records.":
        "Создаёт, извлекает и ищет сохранённые записи памяти.",
    "Projects persisted memories and explicit associations into a separate graph.":
        "Строит отдельный граф из сохранённых воспоминаний и явно заданных ассоциаций.",
    "Normalizes explicitly registered concepts and stores provenance-aware typed relations.":
        "Нормализует явно зарегистрированные понятия и хранит типизированные отношения с происхождением.",
    "Projects persisted concepts and explicit typed relations into a separate knowledge graph.":
        "Строит отдельный граф знаний из сохранённых понятий и явно заданных типизированных отношений.",
    "Generates real local text embeddings through FastEmbed; model loading is lazy.":
        "Создаёт реальные локальные векторные представления текста через FastEmbed; модель загружается при первом обращении.",
    "Stores model-specific vectors separately from source memory records.":
        "Хранит векторы каждой модели отдельно от исходных записей памяти.",
    "Indexes active memories and retrieves them by vector similarity.":
        "Индексирует активные воспоминания и извлекает их по близости векторных представлений.",
    "Maintains bounded task contexts, active focus, temporary items and explicit routing events.":
        "Управляет ограниченными контекстами текущих задач, фокусом внимания, временными элементами и явными событиями маршрутизации.",
    "Opt-in local Ollama adapter; model discovery and health checks occur only on explicit request.":
        "Локальный адаптер Ollama; поиск моделей и проверка соединения выполняются только по явному запросу.",
    "Builds bounded read-only snapshots from real Runtime services.":
        "Формирует ограниченные снимки реального состояния Runtime только для чтения.",
    "Passes bounded context to a configured provider and returns text without tools or automatic writes.":
        "Передаёт ограниченный контекст провайдеру и возвращает текст без инструментов и автоматических записей.",
    "Runs bounded explicit reflection cycles; scheduler is stopped until explicit start.":
        "Выполняет ограниченные циклы осмысления; планировщик остановлен до явного запуска.",
}

COMPONENT_TYPES = {
    "service": "служба",
    "storage": "хранилище",
    "runtime": "среда выполнения",
}

STATUSES = {
    "active": "активен",
    "inactive": "неактивен",
    "error": "ошибка",
}

EVENT_TYPES = {
    "runtime.started": "система запущена",
    "runtime.stopped": "система остановлена",
    "component.selected": "выбран компонент",
    "memory.created": "создана запись памяти",
    "memory.associated": "создана ассоциация памяти",
    "memory.association_reclassified": "переклассифицирована ассоциация памяти",
    "memory.updated": "изменена запись памяти",
    "memory.archived": "запись памяти отправлена в архив",
    "concept.created": "создано понятие",
    "concept.alias_added": "добавлен вариант названия понятия",
    "memory.concept_linked": "воспоминание связано с понятием",
    "concept.related": "создано отношение понятий",
    "memory.semantic_index_updated": "обновлён семантический индекс",
    "working_memory.context_created": "создан контекст рабочей памяти",
    "working_memory.context_active": "контекст рабочей памяти активирован",
    "working_memory.context_paused": "контекст рабочей памяти приостановлен",
    "working_memory.context_closed": "контекст рабочей памяти закрыт",
    "working_memory.item_added": "элемент добавлен в рабочую память",
    "working_memory.memory_referenced": "в рабочую память добавлена ссылка на воспоминание",
    "working_memory.focus_changed": "изменён фокус рабочей памяти",
    "working_memory.item_removed": "элемент освобождён из рабочей памяти",
    "working_memory.route_requested": "отправлен запрос маршрутизации",
    "llm.chronicle_connected": "подключена локальная модель Хроника",
    "llm.chronicle_disconnected": "локальная модель Хроника отключена",
    "cognition.cycle.started": "начат когнитивный цикл",
    "cognition.cycle.completed": "когнитивный цикл завершён",
    "cognition.cycle.failed": "когнитивный цикл завершился ошибкой",
    "cognition.cycle.cancelled": "когнитивный цикл отменён",
    "cognition.cycle.skipped": "когнитивный цикл пропущен",
    "cognition.cycle.scheduler_started": "планировщик когнитивного цикла запущен",
    "cognition.cycle.scheduler_start_failed": "не удалось запустить планировщик когнитивного цикла",
    "cognition.cycle.budget_exhausted": "бюджет когнитивного цикла исчерпан",
    "cognition.cycle.paused": "когнитивный цикл приостановлен",
    "cognition.cycle.resumed": "когнитивный цикл продолжен",
}

EVENT_MESSAGES = {
    "NEUROCORE runtime started": "Среда выполнения NEUROCORE запущена.",
    "NEUROCORE runtime stopped": "Среда выполнения NEUROCORE остановлена.",
    "Создана запись памяти": "Создана запись памяти.",
    "Создана связь между воспоминаниями": "Создана связь между воспоминаниями.",
    "Создана типизированная связь между воспоминаниями": "Создана типизированная связь между воспоминаниями.",
    "Переклассифицирована связь памяти": "Переклассифицирована связь памяти.",
    "Запись памяти изменена": "Запись памяти изменена.",
    "Запись памяти перемещена в архив": "Запись памяти перемещена в архив.",
    "Создано понятие": "Создано понятие.",
    "Добавлен вариант названия понятия": "Добавлен вариант названия понятия.",
    "Воспоминание связано с понятием": "Воспоминание связано с понятием.",
    "Создано типизированное отношение понятий": "Создано типизированное отношение понятий.",
    "Семантический индекс обновлён": "Семантический индекс обновлён.",
    "Working-memory context created": "Создан контекст рабочей памяти.",
    "Working-memory context active": "Контекст рабочей памяти активирован.",
    "Working-memory context paused": "Контекст рабочей памяти приостановлен.",
    "Working-memory context closed": "Контекст рабочей памяти закрыт.",
    "Text added to working memory": "Текст добавлен в рабочую память.",
    "Long-term memory referenced in working context": "В рабочую память добавлена ссылка на долговременное воспоминание.",
    "Working-memory focus changed": "Изменён фокус рабочей памяти.",
    "Item removed from active working memory": "Элемент освобождён из рабочей памяти.",
}

RELATIONS = {
    "depends_on": "зависит от",
}

ASSOCIATION_KINDS = {
    "related_to": "связано с",
    "supports": "подтверждает",
    "contradicts": "противоречит",
    "causes": "вызывает",
    "precedes": "предшествует",
    "derived_from": "получено из",
    "legacy_custom": "старый пользовательский тип",
}


def area(value: str) -> str:
    return AREAS.get(value, value)


def component_name(value: str) -> str:
    return COMPONENT_NAMES.get(value, value)


def description(value: str) -> str:
    return COMPONENT_DESCRIPTIONS.get(value, value)


def component_type(value: str) -> str:
    return COMPONENT_TYPES.get(value, value)


def status(value: str) -> str:
    return STATUSES.get(value, value)


def event_type(value: str) -> str:
    return EVENT_TYPES.get(value, value)


def event_message(event_type_value: str, message: str) -> str:
    if message in EVENT_MESSAGES:
        return EVENT_MESSAGES[message]
    if event_type_value == "component.selected" and message.startswith("Selected component: "):
        raw_name = message.removeprefix("Selected component: ")
        return f"Выбран компонент: {component_name(raw_name)}"
    return message


def memory_type(value: str) -> str:
    return {"episodic": "эпизодическая", "semantic": "семантическая"}.get(value, value)


def association_kind(value: str) -> str:
    return ASSOCIATION_KINDS.get(value, value)
