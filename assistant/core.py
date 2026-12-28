"""Trusted application core: owns tools, permissions, and intelligence."""

from tools.registry import ToolRegistry
from tools.permissions import PermissionManager
from tools.approval import ApprovalManager
from tools.action_engine import ActionEngine
from tools.policy import AutonomyPolicy
from tools.builtin import register_builtin_tools
from tools.mac import register_mac_tools
from assistant.intent_router import IntentRouter
from assistant.model_settings import get_chat_model
from assistant.intelligence import IntelligenceEngine, OllamaClient


class SHWANCore:
    def __init__(
        self,
        ollama_client=None,
        chat_model=None,
        policy=None,
        task_store=None,
        verifier=None,
    ):
        self.registry = ToolRegistry()
        self.policy = policy or AutonomyPolicy()
        self.permission_manager = PermissionManager(self.policy)
        self.approval_manager = ApprovalManager()
        register_builtin_tools(self.registry)
        register_mac_tools(self.registry)
        self.action_engine = ActionEngine(
            self.registry, self.permission_manager, self.approval_manager
        )
        self.intent_router = IntentRouter(self.registry)
        self.ollama_client = ollama_client or OllamaClient(model=chat_model or get_chat_model())
        self.task_store = task_store
        self.intelligence = IntelligenceEngine(
            client=self.ollama_client,
            registry=self.registry,
            action_engine=self.action_engine,
            permission_manager=self.permission_manager,
            task_store=task_store,
            verifier=verifier,
        )

    def execute_tool(self, tool_name: str, arguments: dict):
        return self.action_engine.execute(tool_name, arguments)

    def recognize_intent(self, user_input: str):
        return self.intent_router.recognize(user_input)

    def process_message(
        self,
        user_input: str,
        conversation=None,
        memories=None,
        *,
        reply_language=None,
        provenance: str = "text",
    ):
        """Run model-assisted reasoning after deterministic routes have had first refusal."""
        return self.intelligence.process(
            user_input, conversation, memories,
            reply_language=reply_language, provenance=provenance,
        )

    def resume_task(self, task_id: str | None = None, *, reply_language=None):
        """Resume an interrupted or pending structured task."""
        return self.intelligence.resume_task(task_id=task_id, reply_language=reply_language)
