"""Application-independent runtime and initial real component topology."""
from __future__ import annotations

from pathlib import Path
from threading import Lock
from typing import Any

from neurocore.core.components import ComponentDescriptor, ComponentRegistry
from neurocore.core.events import EventBus, SystemEvent
from neurocore.core.graph import GraphService
from neurocore.storage.sqlite_store import SQLiteStore
from neurocore.memory.service import MemoryService
from neurocore.memory.graph import MemoryGraphService
from neurocore.knowledge_service import KnowledgeService
from neurocore.knowledge_graph import ConceptGraphService
from neurocore.memory.semantic import SemanticMemoryService
from neurocore.consolidation import ConsolidationService
from neurocore.working_memory import WorkingMemoryService
from neurocore.tasks import TaskService
from neurocore.goals import GoalService
from neurocore.attention import AttentionService
from neurocore.llm.ollama import OllamaConfig, OllamaProvider, ProviderUnavailableError
from neurocore.llm.context import CognitiveContextBuilder
from neurocore.llm.service import LLMService
from neurocore.cognition.cycle import CognitiveCycleService
from neurocore.conversation import ConversationService
from neurocore.cognition.understanding import InputUnderstandingService
from neurocore.cognition.memory_intake import MemoryCandidateQueryService, MemoryIntakeService
from neurocore.agent import AgentController
from neurocore.cognition.executive import OperationLedger, ExecutionPlanService, OutcomeEvaluator
from neurocore.cognition.autonomy import AutonomyScheduler
from neurocore.cognition.heartbeat import HeartbeatService
from neurocore.cognition.persona import PersonaProfileService
from neurocore.cognition.appraisal import AppraisalService
from neurocore.cognition.feedback import FeedbackService
from neurocore.memory.retention import MemoryRetentionService
from neurocore.tools.json_parser import JSONParser
from neurocore.tools.system_info import SystemInfoService
from neurocore.tools.system_time import SystemTimeService
from neurocore.tools.file_sandbox import FileSandboxService
from neurocore.tools.workspace import WorkspaceService
from neurocore.tools.project_backup import ProjectBackupService
from neurocore.tools.restricted_sandbox import RestrictedSandbox


class NeuroCore:
    """Owns core services. UI is an observer and is not required for operation."""

    COMPONENTS = (
        ComponentDescriptor(
            component_id="core.event_bus", name="Event Bus", area="Core Runtime",
            component_type="service", description="Dispatches factual runtime events to subscribers.",
        ),
        ComponentDescriptor(
            component_id="core.component_registry", name="Component Registry", area="Core Runtime",
            component_type="service", description="Registers real runtime components and declared dependencies.",
            dependencies=("core.event_bus",),
        ),
        ComponentDescriptor(
            component_id="storage.sqlite_store", name="SQLite Store", area="Persistence",
            component_type="storage", description="Persists component topology and runtime event history.",
        ),
        ComponentDescriptor(
            component_id="core.graph_service", name="Graph Service", area="Graph Model",
            component_type="service", description="Projects registered components and dependencies into a graph.",
            dependencies=("core.component_registry", "storage.sqlite_store"),
        ),
        ComponentDescriptor(
            component_id="core.runtime", name="NEUROCORE Runtime", area="Core Runtime",
            component_type="runtime", description="Composes services and owns the application lifecycle.",
            dependencies=("core.event_bus", "core.component_registry", "storage.sqlite_store", "core.graph_service"),
        ),
        ComponentDescriptor(
            component_id="memory.memory_service", name="Memory Service", area="Memory System",
            component_type="service", description="Creates, retrieves and searches persisted memory records.",
            dependencies=("storage.sqlite_store", "core.event_bus"),
        ),
        ComponentDescriptor(
            component_id="cognition.feedback", name="User Feedback", area="Cognition",
            component_type="service", description="Persists explicit user ratings of memory importance and extraction quality.",
            dependencies=("storage.sqlite_store",),
        ),
        ComponentDescriptor(
            component_id="memory.retention", name="Memory Retention", area="Memory System",
            component_type="service", description="Previews old low-importance memory candidates and archives only explicitly selected records.",
            dependencies=("memory.memory_service", "storage.sqlite_store"),
        ),
        ComponentDescriptor(
            component_id="memory.memory_graph_service", name="Memory Graph Service", area="Memory System",
            component_type="service", description="Projects persisted memories and explicit associations into a separate graph.",
            dependencies=("memory.memory_service",),
        ),
        ComponentDescriptor(
            component_id="knowledge.concept_service", name="Concept Service", area="Knowledge Model",
            component_type="service", description="Normalizes explicitly registered concepts and stores provenance-aware typed relations.",
            dependencies=("storage.sqlite_store", "core.event_bus", "memory.memory_service"),
        ),
        ComponentDescriptor(
            component_id="knowledge.concept_graph_service", name="Concept Graph Service", area="Knowledge Model",
            component_type="service", description="Projects persisted concepts and explicit typed relations into a separate knowledge graph.",
            dependencies=("knowledge.concept_service",),
        ),
        ComponentDescriptor(
            component_id="memory.embedding_provider", name="Local Embedding Provider", area="Semantic Memory",
            component_type="service", description="Generates real local text embeddings through FastEmbed; model loading is lazy.",
        ),
        ComponentDescriptor(
            component_id="memory.vector_index", name="SQLite Vector Index", area="Semantic Memory",
            component_type="storage", description="Stores model-specific vectors separately from source memory records.",
            dependencies=("storage.sqlite_store",),
        ),
        ComponentDescriptor(
            component_id="memory.semantic_memory_service", name="Semantic Memory Service", area="Semantic Memory",
            component_type="service", description="Indexes active memories and retrieves them by vector similarity.",
            dependencies=("memory.memory_service", "memory.embedding_provider", "memory.vector_index"),
        ),
        ComponentDescriptor(
            component_id="knowledge.consolidation_service", name="Knowledge Consolidation Service", area="Knowledge Model",
            component_type="service", description="Extracts verbatim knowledge candidates from semantic memories and manages human review with source provenance.",
            dependencies=("memory.memory_service", "knowledge.concept_service", "storage.sqlite_store", "core.event_bus"),
        ),
        ComponentDescriptor(
            component_id="tasks.task_service", name="Task Service", area="Task Management",
            component_type="service", description="Persists explicitly declared user tasks and interruption history; does not perform autonomous goal planning or attention.",
            dependencies=("storage.sqlite_store", "core.event_bus"),
        ),
        ComponentDescriptor(
            component_id="goals.goal_service", name="Goal Service", area="Goal Management",
            component_type="service", description="Persists explicit goal hierarchies and audited lifecycle transitions; does not manage task execution.",
            dependencies=("storage.sqlite_store", "core.event_bus"),
        ),
        ComponentDescriptor(
            component_id="working_memory.service", name="Working Memory Service", area="Working Memory",
            component_type="service", description="Maintains bounded task contexts, active focus, temporary items and explicit routing events.",
            dependencies=("storage.sqlite_store", "core.event_bus", "core.component_registry", "memory.memory_service"),
        ),
        ComponentDescriptor(
            component_id="attention.attention_service", name="Attention Service", area="Attention",
            component_type="service", description="Ranks real active items in the explicitly selected working context and records explainable focus decisions.",
            dependencies=("working_memory.service", "tasks.task_service", "goals.goal_service", "storage.sqlite_store", "core.event_bus"),
        ),
        ComponentDescriptor(
            component_id="llm.ollama_provider", name="Ollama Provider", area="LLM Integration",
            component_type="service", description="Opt-in local Ollama adapter; model discovery and health checks occur only on explicit request.",
            dependencies=("core.event_bus",),
        ),
        ComponentDescriptor(
            component_id="llm.cognitive_context_builder", name="Cognitive Context Builder", area="LLM Integration",
            component_type="service", description="Builds bounded read-only snapshots from real Runtime services.",
            dependencies=("memory.memory_service", "working_memory.service", "tasks.task_service", "goals.goal_service", "attention.attention_service", "cognition.memory_candidate_query"),
        ),
        ComponentDescriptor(
            component_id="llm.llm_service", name="LLM Service", area="LLM Integration",
            component_type="service", description="Passes bounded context to a configured provider and returns text without tools or automatic writes.",
            dependencies=("llm.ollama_provider", "llm.cognitive_context_builder"),
        ),
        ComponentDescriptor(
            component_id="llm.conversation_service", name="Conversation LLM Service", area="Agent Interaction",
            component_type="service", description="Generates dialogue responses with bounded read-only cognitive context and no tools.",
            dependencies=("llm.ollama_provider", "llm.cognitive_context_builder"),
        ),
        ComponentDescriptor(
            component_id="llm.agent_proposal_service", name="Agent Proposal LLM Service", area="Agent Interaction",
            component_type="service", description="Generates structured action proposals; it cannot execute tools or persist changes.",
            dependencies=("llm.ollama_provider", "llm.cognitive_context_builder"),
        ),
        ComponentDescriptor(
            component_id="conversation.service", name="Chronicle Conversation", area="Agent Interaction",
            component_type="service", description="Maintains bounded dialogue history separate from cognitive memory; read-only in 0.9.5-A.",
            dependencies=("llm.conversation_service", "core.event_bus", "cognition.input_understanding", "cognition.memory_intake"),
        ),
        ComponentDescriptor(
            component_id="cognition.input_understanding", name="Input Understanding Service", area="Dialogue Cognition",
            component_type="service", description="Extracts conservative linguistic cues and temporal markers from dialogue without asserting facts or writing memory.",
            dependencies=("core.event_bus",),
        ),
        ComponentDescriptor(
            component_id="cognition.memory_candidate_query", name="Memory Candidate Query", area="Dialogue Cognition",
            component_type="service", description="Read-only bounded queries over persistent dialogue memory candidates.",
            dependencies=("storage.sqlite_store",),
        ),
        ComponentDescriptor(
            component_id="cognition.memory_intake", name="Dialogue Memory Intake", area="Dialogue Cognition",
            component_type="service", description="Creates provenance-backed memory review proposals from explicit dialogue claims; never promotes them automatically.",
            dependencies=("cognition.input_understanding", "memory.memory_service", "cognition.memory_candidate_query", "llm.agent_proposal_service", "core.event_bus"),
        ),
        ComponentDescriptor(
            component_id="agent.controller", name="Agent Controller", area="Agent Interaction",
            component_type="service", description="Validates Chronicle action proposals and dispatches explicitly approved allowlisted actions through Runtime services.",
            dependencies=(
                "conversation.service", "llm.agent_proposal_service", "goals.goal_service",
                "tasks.task_service", "working_memory.service", "memory.memory_service",
                "knowledge.concept_service", "knowledge.consolidation_service",
                "attention.attention_service", "cognition.memory_intake", "core.event_bus",
            ),
        ),
        ComponentDescriptor(
            component_id="cognition.operation_ledger", name="Operation Ledger", area="Executive Function",
            component_type="service", description="Persists plan approvals, execution checkpoints, results and interrupted-operation recovery.",
            dependencies=("storage.sqlite_store", "core.event_bus"),
        ),
        ComponentDescriptor(
            component_id="cognition.outcome_evaluator", name="Outcome Evaluator", area="Executive Function",
            component_type="service", description="Verifies supported action postconditions against actual Runtime state without writing data.",
            dependencies=("tasks.task_service", "goals.goal_service", "working_memory.service",
                          "memory.memory_service", "knowledge.concept_service", "cognition.memory_intake"),
        ),
        ComponentDescriptor(
            component_id="cognition.execution_planner", name="Execution Planner", area="Executive Function",
            component_type="service", description="Validates bounded multi-step plans and executes one separately approved step at a time.",
            dependencies=("agent.controller", "llm.agent_proposal_service", "cognition.operation_ledger", "cognition.outcome_evaluator", "core.event_bus"),
        ),
        ComponentDescriptor(
            component_id="cognition.cycle_service", name="Cognitive Cycle Service", area="Cognition",
            component_type="service", description="Runs bounded explicit reflection cycles; scheduler is stopped until explicit start.",
            dependencies=("llm.llm_service", "core.event_bus"),
        ),
        ComponentDescriptor(
            component_id="cognition.autonomy_scheduler", name="Autonomy Scheduler", area="Executive Function",
            component_type="service", description="Runs opt-in bounded autonomous plans with session budgets, local safe-action policy, verified outcomes and a global stop boundary.",
            dependencies=("cognition.execution_planner", "cognition.operation_ledger", "agent.controller", "core.event_bus"),
        ),
        ComponentDescriptor(
            component_id="cognition.heartbeat", name="Heartbeat Service", area="Executive Function",
            component_type="service", description="Opt-in idle monitor that starts at most one already-approved durable plan per user-idle period; never creates goals or grants permissions.",
            dependencies=("cognition.autonomy_scheduler", "cognition.operation_ledger", "core.event_bus"),
        ),
        ComponentDescriptor(
            component_id="cognition.persona_profile", name="Persona Profile Service", area="Agent Identity",
            component_type="service", description="Loads an editable local personality profile, keeps it separate from memory and permissions, and applies it as bounded style guidance to dialogue and cognition prompts.",
            dependencies=("storage.sqlite_store", "core.event_bus"),
        ),
        ComponentDescriptor(
            component_id="cognition.appraisal", name="Appraisal Service", area="Dialogue Cognition",
            component_type="service", description="Produces explainable heuristic salience and emotion-language labels without asserting facts or writing memory.",
            dependencies=("cognition.input_understanding", "core.event_bus"),
        ),
        ComponentDescriptor(
            component_id="tools.system_info", name="System Info", area="Agent Capabilities",
            component_type="service", description="Exposes read-only OS, CPU, memory and disk capacity diagnostics without hostnames, usernames, environment variables or network addresses.",
        ),
        ComponentDescriptor(
            component_id="tools.system_time", name="System Time", area="Agent Capabilities",
            component_type="service", description="Returns the actual local wall-clock time and timezone of the NEUROCORE host.",
        ),
        ComponentDescriptor(
            component_id="tools.file_sandbox", name="Project File Sandbox", area="Agent Capabilities",
            component_type="service", description="Performs audited file and directory operations inside the fixed project sandbox only; no arbitrary shell or process execution.",
        ),
        ComponentDescriptor(
            component_id="tools.json_parser", name="JSON Parser", area="Agent Capabilities",
            component_type="service", description="Parses bounded JSON data without evaluating or executing its contents.",
        ),
        ComponentDescriptor(
            component_id="tools.workspace", name="Scoped Workspace", area="Agent Capabilities",
            component_type="service", description="Reads, lists and writes allowlisted UTF-8 text files only inside a dedicated workspace; no shell or code execution.",
        ),
        ComponentDescriptor(
            component_id="tools.project_backup", name="Project Backup", area="Agent Capabilities",
            component_type="service", description="Creates and verifies ZIP backups only for user-registered project directories, excluding known secret-file patterns and generated dependencies.",
        ),
        ComponentDescriptor(
            component_id="tools.restricted_sandbox", name="Restricted Sandbox", area="Agent Capabilities",
            component_type="service", description="Executes a bounded allowlisted Python-like AST subset without imports, filesystem, network, process or reflection access.",
        ),
    )

    def __init__(self, data_dir: Path, embedding_model: str | None = None) -> None:
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.event_bus = EventBus()
        self.model_request_lock = Lock()
        self.registry = ComponentRegistry()
        self.store = SQLiteStore(self.data_dir / "neurocore.sqlite3")
        self.persona = PersonaProfileService(self.data_dir, self)
        self.system_info = SystemInfoService(self.data_dir)
        self.system_time = SystemTimeService()
        self.json_parser = JSONParser()
        project_root = Path(__file__).resolve().parents[2]
        self.file_sandbox = FileSandboxService(
            project_root / "sandbox",
            audit_path=self.data_dir / "file_sandbox_audit.jsonl",
        )
        self.workspace = WorkspaceService(
            self.data_dir / "workspace",
            config_path=self.data_dir / "workspace_root.txt",
        )
        self.project_backups = ProjectBackupService(self.data_dir)
        self.sandbox = RestrictedSandbox()
        self.graph = GraphService(self.registry, self.store)
        self.memory = MemoryService(self.store, self.event_bus)
        self.feedback = FeedbackService(self.data_dir)
        self.memory_retention = MemoryRetentionService(self.memory, self)
        self.memory_graph = MemoryGraphService(self.memory)
        self.knowledge = KnowledgeService(self.store, self.event_bus)
        self.knowledge_graph = ConceptGraphService(self.knowledge)
        self.semantic_memory = SemanticMemoryService(
            self.store, self.event_bus, model_name=embedding_model
        )
        self.consolidation = ConsolidationService(self.store, self.event_bus)
        self.tasks = TaskService(self.store, self.event_bus)
        self.goals = GoalService(self.store, self.event_bus)
        self.working_memory = WorkingMemoryService(self.store, self.event_bus, self.memory, self.registry)
        self.event_bus.subscribe(self.store.save_event)
        self.attention = AttentionService(
            self.store, self.event_bus, self.working_memory, self.tasks, self.goals,
        )
        self.ollama_endpoint = "http://127.0.0.1:11434"
        self.allow_ollama_lan = False
        self.chronicle_provider = OllamaProvider(
            OllamaConfig(endpoint=self.ollama_endpoint, allow_lan=self.allow_ollama_lan)
        )
        self.cognitive_context = CognitiveContextBuilder(self)
        self.llm = LLMService(
            self.chronicle_provider,
            self.cognitive_context,
            system_prompt=(
                "Ты — пассивный языковой слой NEUROCORE. Контекст предоставлен только для чтения. "
                "Опирайся на реальные данные, отделяй факты от выводов и явно отмечай неизвестное. "
                "Не выдумывай воспоминания, связи, цели, задачи или события. "
                "Не утверждай, что изменил состояние системы. Не выполняй и не предлагай исполнять команды."
            ),
            component_id="llm.llm_service",
        )
        self.persona.apply(self.llm)
        self.cognitive_cycle = CognitiveCycleService(
            self, self.llm, self.event_bus,
        )
        self.conversation_llm = LLMService(
            self.chronicle_provider, self.cognitive_context,
            system_prompt=(
                "Ты — Хроника, виртуальный когнитивный агент, работающий на платформе NEUROCORE. "
                "Твоя идентичность задаётся объектом system_identity в контексте: Хроника — имя агента, "
                "NEUROCORE — платформа, model_tag — техническое имя языковой модели. Не смешивай эти три понятия. "
                "Для текущей версии платформы доверяй platform_version из system_identity, а не старым записям рабочей памяти. "
                "Используй только предоставленные фактические данные; отделяй факты, выводы и неизвестное. "
                "При использовании retrieved_memories указывай точный memory_id в квадратных скобках и по возможности source/created_at. "
                "Не выдумывай ID и не цитируй память, которой нет в контексте. "
                "Прямое lexical/semantic совпадение отличается от graph-соседства: связь показывает отношение, но сама по себе не доказывает утверждение. "
                "Если evidence отсутствует или противоречив, прямо обозначь это; не подменяй отсутствие записи уверенностью. "
                "Не выдумывай воспоминания, цели, задачи, ассоциации, понятия или события. "
                "Если user_profile содержит подтверждённое имя или роль, используй её с точным memory_id. "
                "Если пользователь только что сообщил имя или роль и это видно среди pending_dialogue_memory_candidates, "
                "можешь признать, что он это сообщил сейчас, но обязательно обозначь, что запись ещё не подтверждена. "
                "Не говори, что пользователь неизвестен, если его сообщение прямо содержит эти сведения; отличай текущую реплику от подтверждённого профиля. "
                "Обычный чат является read-only и сам по себе ничего не меняет. "
                "Для каждого нового сообщения сначала определи его коммуникативный тип: вопрос, утверждение/факт, "
                "эпизодическое воспоминание, коррекция, предпочтение/правило, намерение/команда, цель/задача, "
                "гипотеза/мнение, эмоциональное сообщение, цитата или неоднозначное сообщение. "
                "Типы могут сочетаться: например, пользователь может одновременно сообщать факт и задавать вопрос. "
                "Не превращай вопрос, гипотезу, цитату, отрицание или ролевую фразу в факт о пользователе. "
                "Отличай событие из прошлого от устойчивого факта и учитывай время: когда произошло событие и когда о нём сообщили. "
                "Если пользователь исправляет прежние сведения, явно сравни старую и новую информацию; не скрывай противоречие. "
                "При ссылке на прошлый разговор сначала проверь предоставленную историю и найденные воспоминания; "
                "если подтверждения нет, прямо скажи, что не нашла запись, и не выдумывай подробности. "
                "Отделяй дословно сказанное пользователем от своей интерпретации и вывода. "
                "Если смысл или временная привязка неоднозначны и это влияет на ответ, задай один точный уточняющий вопрос. "
                "Не заявляй, что сохранила сообщение в долговременную память: обычный чат пока не сохраняет его автоматически. "
                "Изменения состояния выполняются только отдельным режимом предложения действия через AgentController; "
                "не утверждай, что действие выполнено, пока Runtime не вернул подтверждённый результат."
            ),
            component_id="llm.conversation_service",
        )
        self.persona.apply(self.conversation_llm)
        self.input_understanding = InputUnderstandingService()
        self.appraisal = AppraisalService()
        self.memory_candidate_query = MemoryCandidateQueryService(self.store)
        self.memory_intake = MemoryIntakeService(self.memory, self, self.memory_candidate_query)
        self.conversation = ConversationService(self.conversation_llm, self)
        self.agent_llm = LLMService(
            self.chronicle_provider, self.cognitive_context,
            system_prompt=(
                "Ты — планировщик действий агента Хроника на платформе NEUROCORE. "
                "Твоя задача — предложить ровно одну операцию через явно перечисленный allowlist. "
                "Ты не выполняешь операцию и не имеешь прямого доступа к SQLite, ОС, файлам, shell, Python или HTTP. "
                "Используй только реальные идентификаторы и факты из system_state, текущего контекста и диалога. "
                "Не создавай знания из предположений; не выдумывай ID; не подменяй отсутствующие данные. "
                "Для изменений существующих данных указывай точные ID и обоснование. "
                "Возвращай только JSON по схеме запроса, без Markdown и текста вне JSON."
            ),
            max_prompt_chars=20000,
            component_id="llm.agent_proposal_service",
        )
        self.agent = AgentController(self, self.agent_llm)
        self.operation_ledger = OperationLedger(self)
        self.outcome_evaluator = OutcomeEvaluator(self)
        self.execution_plans = ExecutionPlanService(self, self.operation_ledger)
        self.autonomy_scheduler = AutonomyScheduler(self)
        self.heartbeat = HeartbeatService(self)
        self.chronicle_connected = False
        self._closed = False
        self._register_initial_components()
        self.registry.validate_dependencies()
        self.emit("runtime.started", "core.runtime", "NEUROCORE runtime started")

    def _register_initial_components(self) -> None:
        for descriptor in self.COMPONENTS:
            self.registry.register(descriptor)
            self.store.save_component(descriptor)
        for descriptor in self.COMPONENTS:
            for dependency in descriptor.dependencies:
                self.store.save_connection(descriptor.component_id, dependency, "depends_on")

    def emit(self, event_type: str, source_id: str, message: str,
             data: dict[str, Any] | None = None) -> SystemEvent:
        event = SystemEvent.create(event_type, source_id, message, data)
        self.event_bus.publish(event)
        return event

    def record_selection(self, component_id: str) -> None:
        component = self.registry.get(component_id)
        self.emit("component.selected", component_id,
                  f"Selected component: {component.name}", {"area": component.area})

    def discover_chronicle_models(
        self, endpoint: str | None = None, *, allow_lan: bool = False
    ) -> tuple[str, ...]:
        """Explicitly query the local Ollama catalog; Runtime startup stays offline."""
        config = OllamaConfig(
            endpoint=endpoint or self.ollama_endpoint,
            allow_lan=allow_lan,
        )
        return OllamaProvider(config).list_models()

    def connect_chronicle(
        self,
        model: str,
        endpoint: str | None = None,
        *,
        allow_lan: bool = False,
        timeout_seconds: float = 300.0,
        temperature: float = 0.2,
        num_ctx: int = 4096,
        think: bool | str | None = False,
    ):
        if not model or not model.strip():
            raise ValueError("An explicit Ollama model tag is required")
        if self._closed:
            raise RuntimeError("Runtime is closed")
        if self.cognitive_cycle.snapshot()["state"] != "stopped":
            raise RuntimeError("Stop the cognitive cycle before changing its provider")
        if getattr(self, "autonomy_scheduler", None) is not None and self.autonomy_scheduler.is_active:
            raise RuntimeError("Stop autonomous execution before changing the Chronicle provider")
        if self.conversation.is_busy or self.agent.is_busy:
            raise RuntimeError("Finish or cancel the active Chronicle request before changing its provider")
        config = OllamaConfig(
            endpoint=endpoint or self.ollama_endpoint,
            model=model.strip(),
            enabled=True,
            timeout_seconds=timeout_seconds,
            temperature=temperature,
            num_ctx=num_ctx,
            allow_lan=allow_lan,
            think=think,
        )
        provider = OllamaProvider(config)
        health = provider.health()
        if not health.available:
            raise ProviderUnavailableError(health.details)
        self.chronicle_provider = provider
        self.llm.provider = provider
        self.conversation_llm.provider = provider
        self.agent_llm.provider = provider
        self.ollama_endpoint = config.endpoint
        self.allow_ollama_lan = config.allow_lan
        self.cognitive_cycle.stop_timeout_seconds = config.timeout_seconds + 10.0
        self.chronicle_connected = True
        self.emit(
            "llm.chronicle_connected", "llm.ollama_provider",
            "Локальная модель Хроника подключена",
            {"provider": provider.NAME, "model": config.model, "endpoint": config.endpoint},
        )
        return health

    def disconnect_chronicle(self) -> None:
        if self._closed:
            raise RuntimeError("Runtime is closed")
        if self.conversation.is_busy or self.agent.is_busy or self.autonomy_scheduler.is_active:
            raise RuntimeError("Stop active Chronicle or autonomous work before disconnecting")
        if not self.cognitive_cycle.stop(wait=True):
            raise RuntimeError("Cognitive cycle did not stop; Chronicle remains connected")
        current = self.chronicle_provider.config
        self.chronicle_provider = OllamaProvider(OllamaConfig(
            endpoint=current.endpoint,
            allow_lan=current.allow_lan,
        ))
        self.llm.provider = self.chronicle_provider
        self.conversation_llm.provider = self.chronicle_provider
        self.agent_llm.provider = self.chronicle_provider
        self.cognitive_cycle.stop_timeout_seconds = 310.0
        was_connected = self.chronicle_connected
        self.chronicle_connected = False
        if was_connected:
            self.emit(
                "llm.chronicle_disconnected", "llm.ollama_provider",
                "Локальная модель Хроника отключена",
                {"provider": "ollama", "model": current.model},
            )

    def request_global_stop(self) -> None:
        """Request a safe stop across dialogue, agent, cognitive cycle and active plan."""
        if self.conversation.is_busy:
            self.conversation.cancel()
        if self.agent.is_busy:
            self.agent.cancel()
        self.execution_plans.cancel_proposal()
        self.heartbeat.disable(reason="global_stop")
        self.autonomy_scheduler.request_stop()
        self.file_sandbox.request_stop()
        self.memory_intake.cancel_extraction()
        self.cognitive_cycle.request_stop()
        if self.operation_ledger.available:
            for plan in self.operation_ledger.list_plans(limit=100):
                if plan["status"] in {"draft", "active"}:
                    self.operation_ledger.request_stop(plan["plan_id"])
        self.emit(
            "runtime.stop_requested", "core.runtime",
            "Запрошена глобальная безопасная остановка NEUROCORE",
            {"conversation_busy": self.conversation.is_busy,
             "agent_busy": self.agent.is_busy,
             "execution_step_running": self.operation_ledger.has_running_steps},
        )

    def close(self) -> None:
        if self._closed:
            return
        self.file_sandbox.request_stop()
        if not self.heartbeat.close(timeout=5.0):
            raise RuntimeError("Heartbeat worker did not stop before Runtime shutdown")
        if not self.autonomy_scheduler.close(timeout=310.0):
            raise RuntimeError("Autonomous execution did not stop before Runtime shutdown")
        if self.operation_ledger.has_running_steps:
            raise RuntimeError(
                "A plan step is still executing. Request stop and wait for its checkpoint before closing Runtime."
            )
        if not self.memory_intake.close(timeout=310.0):
            raise RuntimeError("Semantic memory extraction did not stop before Runtime shutdown")
        if not self.execution_plans.close(timeout=310.0):
            raise RuntimeError("Plan proposal did not stop before Runtime shutdown")
        if not self.agent.close(timeout=310.0):
            raise RuntimeError("Agent proposal did not stop before Runtime shutdown")
        if not self.conversation.close(timeout=310.0):
            raise RuntimeError("Chronicle chat did not stop before Runtime shutdown")
        self.cognitive_cycle.close()
        self.emit("runtime.stopped", "core.runtime", "NEUROCORE runtime stopped")
        self.store.close()
        self._closed = True
