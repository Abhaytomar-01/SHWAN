"""Comprehensive behavioral tests for SHWAN Intelligence 2.0."""

import json
import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from cryptography.fernet import Fernet

from assistant import model_router
from assistant.core import SHWANCore
from assistant.intelligence.context import SessionTaskContext
from assistant.intelligence.coordinator import TaskCoordinator
from assistant.intelligence.engine import IntelligenceEngine
from assistant.intelligence.schemas import (
    FailureKind,
    OutcomeStatus,
    PlanValidationError,
    RequestKind,
    StructuredTask,
    Subtask,
    parse_plan,
)
from assistant.intelligence.task_store import TaskStore
from assistant.intelligence.verifier import ResultVerifier, VerificationResult
from assistant.main import _handle_message
from assistant.voice import confirm
from security import audit
from tools.action_engine import ActionEngine
from tools.approval import ApprovalManager
from tools.permissions import PermissionLevel, PermissionManager
from tools.policy import ActionRisk, AutonomyMode, AutonomyPolicy
from tools.registry import ToolDefinition, ToolRegistry


class FakeClient:
    def __init__(self, plans=None, reply="Completed summary."):
        self.plans = list(plans or [])
        self.reply = reply
        self.json_calls = []

    def chat_json(self, messages):
        self.json_calls.append(messages)
        return self.plans.pop(0)

    def chat_text(self, messages):
        return self.reply


def _make_stack(tmp_root: Path, mode=AutonomyMode.CONTROLLED, *, encrypt=None, decrypt=None):
    audit_path = tmp_root / "security-events.jsonl"
    if encrypt is None and decrypt is None:
        store = TaskStore(
            tmp_root / "task-state.db",
            require_encryption=False,
            allow_plaintext=True,
        )
    else:
        store = TaskStore(tmp_root / "task-state.db", encrypt=encrypt, decrypt=decrypt)
    registry = ToolRegistry()
    policy = AutonomyPolicy(mode, path=tmp_root / "policy.json")
    permissions = PermissionManager(policy)
    approvals = ApprovalManager()
    action_engine = ActionEngine(registry, permissions, approvals)
    verifier = ResultVerifier()
    return audit_path, store, registry, policy, permissions, action_engine, verifier


class PlanningAndSchemaTests(unittest.TestCase):
    def test_v2_structured_plan_orders_dependencies_topologically(self):
        raw = json.dumps({
            "type": "tool_plan",
            "request_kind": "multi_step",
            "normalized_objective": "Fetch then summarize then save",
            "subtasks": [
                {"id": "s2", "tool": "summarize", "arguments": {"text": "$s1.content"}, "depends_on": ["s1"]},
                {"id": "s1", "tool": "find_doc", "arguments": {"query": "notes"}, "depends_on": [], "idempotent": True},
            ],
        })
        plan = parse_plan(raw, original_objective="Find and summarize notes", provenance="voice")
        self.assertEqual(plan.kind, "tool_plan")
        self.assertEqual(plan.request_kind, RequestKind.MULTI_STEP.value)
        self.assertEqual([s.subtask_id for s in plan.task.subtasks], ["s1", "s2"])
        self.assertEqual(plan.task.provenance, "voice")

    def test_cyclic_and_unknown_dependencies_rejected(self):
        cyclic = json.dumps({
            "type": "tool_plan",
            "subtasks": [
                {"id": "a", "tool": "t1", "arguments": {}, "depends_on": ["b"]},
                {"id": "b", "tool": "t2", "arguments": {}, "depends_on": ["a"]},
            ],
        })
        with self.assertRaises(PlanValidationError):
            parse_plan(cyclic)

        unknown = json.dumps({
            "type": "tool_plan",
            "subtasks": [
                {"id": "a", "tool": "t1", "arguments": {}, "depends_on": ["missing"]},
            ],
        })
        with self.assertRaises(PlanValidationError):
            parse_plan(unknown)

    def test_non_idempotent_step_cannot_enable_retries(self):
        raw = json.dumps({
            "type": "tool_plan",
            "subtasks": [
                {"id": "s1", "tool": "send", "arguments": {}, "idempotent": False, "max_retries": 2},
            ],
        })
        plan = parse_plan(raw)
        self.assertEqual(plan.task.subtasks[0].max_retries, 0)

    def test_legacy_v1_plan_converts_with_sequential_dependencies(self):
        plan = parse_plan(json.dumps({
            "type": "tool_plan",
            "steps": [
                {"tool": "first", "arguments": {}},
                {"tool": "second", "arguments": {}},
            ],
        }))
        self.assertEqual([s.subtask_id for s in plan.task.subtasks], ["s1", "s2"])
        self.assertEqual(plan.task.subtasks[1].depends_on, ("s1",))

    def test_question_and_unsupported_responses_classified(self):
        q = parse_plan(json.dumps({"type": "question", "question": "Which document?"}))
        self.assertEqual(q.request_kind, RequestKind.NEEDS_CLARIFICATION.value)
        u = parse_plan(json.dumps({
            "type": "response",
            "request_kind": "unsupported",
            "response": "I cannot do that.",
        }))
        self.assertEqual(u.request_kind, RequestKind.UNSUPPORTED.value)


class ExecutionCoordinatorTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (
            self.audit_path, self.store, self.registry,
            self.policy, self.permissions, self.action_engine, self.verifier,
        ) = _make_stack(self.root)
        patcher = patch.object(audit, "AUDIT_PATH", self.audit_path)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _register(self, name, handler, level=PermissionLevel.SAFE, risk=None, params=None):
        self.registry.register(ToolDefinition(
            name=name, description=name,
            parameters=params or {"type": "object", "properties": {}, "required": []},
            handler=handler, permission_level=level, risk=risk,
        ))

    def test_dependency_order_and_argument_resolution(self):
        order = []

        def find_doc():
            order.append("find")
            return {"content": "Quarterly plan draft"}

        def summarize(text):
            order.append("summarize")
            return {"summary": f"Summary of: {text}"}

        self._register("find_doc", find_doc)
        self._register("summarize", summarize, params={
            "type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]
        })
        task = StructuredTask(
            task_id="t1", original_objective="Find and summarize",
            normalized_objective="Find and summarize", request_kind="multi_step",
            subtasks=(
                Subtask("s1", "Find", "find_doc", {}, (), idempotent=True),
                Subtask("s2", "Summarize", "summarize", {"text": "$s1.content"}, ("s1",), idempotent=True),
            ),
        )
        coord = TaskCoordinator(self.action_engine, self.permissions, self.verifier, self.store)
        report = coord.execute_task(task)
        self.assertEqual(report.outcome, OutcomeStatus.SUCCESS)
        self.assertEqual(order, ["find", "summarize"])
        self.assertEqual(report.artifacts["s2"]["summary"], "Summary of: Quarterly plan draft")

    def test_failed_prerequisite_blocks_dependents(self):
        dep_called = []
        self._register("fail_step", lambda: (_ for _ in ()).throw(RuntimeError("disk offline")))
        self._register("child_step", lambda: dep_called.append(True))
        task = StructuredTask(
            task_id="t2", original_objective="Chain", normalized_objective="Chain",
            request_kind="multi_step",
            subtasks=(
                Subtask("s1", "Fail", "fail_step", {}, (), idempotent=False),
                Subtask("s2", "Child", "child_step", {}, ("s1",), idempotent=False),
            ),
        )
        coord = TaskCoordinator(self.action_engine, self.permissions, self.verifier, self.store)
        report = coord.execute_task(task)
        self.assertEqual(report.outcome, OutcomeStatus.FAILED)
        self.assertEqual(dep_called, [])
        self.assertEqual(report.task.get_subtask("s2").status, "blocked")
        self.assertEqual(report.task.get_subtask("s2").failure_kind, FailureKind.DEPENDENCY.value)

    def test_conditional_subtask_skips_when_unmet(self):
        called = []
        self._register("fail_first", lambda: (_ for _ in ()).throw(RuntimeError("nope")))
        self._register("only_on_success", lambda: called.append("ran"))
        task = StructuredTask(
            task_id="t3", original_objective="Conditional", normalized_objective="Conditional",
            request_kind="conditional",
            subtasks=(
                Subtask("s1", "First", "fail_first", {}, ()),
                Subtask("s2", "Second", "only_on_success", {}, ("s1",), condition="s1:success"),
            ),
        )
        coord = TaskCoordinator(self.action_engine, self.permissions, self.verifier, self.store)
        report = coord.execute_task(task)
        self.assertEqual(called, [])
        self.assertEqual(report.task.get_subtask("s2").status, "blocked")

    def test_safe_parallel_execution_for_independent_idempotent_steps(self):
        lock = threading.Lock()
        active = 0
        max_active = 0

        def slow_read(label):
            nonlocal active, max_active
            with lock:
                active += 1
                max_active = max(max_active, active)
            time.sleep(0.08)
            with lock:
                active -= 1
            return {"label": label}

        self._register("slow_read", slow_read, params={
            "type": "object", "properties": {"label": {"type": "string"}}, "required": ["label"]
        })
        task = StructuredTask(
            task_id="tpar", original_objective="Parallel reads", normalized_objective="Parallel reads",
            request_kind="multi_step",
            subtasks=(
                Subtask("s1", "R1", "slow_read", {"label": "a"}, (), idempotent=True),
                Subtask("s2", "R2", "slow_read", {"label": "b"}, (), idempotent=True),
            ),
        )
        coord = TaskCoordinator(self.action_engine, self.permissions, self.verifier, self.store)
        report = coord.execute_task(task)
        self.assertEqual(report.outcome, OutcomeStatus.SUCCESS)
        self.assertGreaterEqual(max_active, 2)

    def test_idempotent_retry_succeeds_while_non_idempotent_stops(self):
        attempts = {"idem": 0, "once": 0}

        def flaky_read():
            attempts["idem"] += 1
            if attempts["idem"] < 2:
                raise RuntimeError("transient error")
            return {"ok": True}

        def fail_once():
            attempts["once"] += 1
            raise RuntimeError("failed write")

        self._register("flaky_read", flaky_read)
        self._register("fail_once", fail_once)
        coord = TaskCoordinator(self.action_engine, self.permissions, self.verifier, self.store)

        t_ok = StructuredTask(
            task_id="t_retry", original_objective="Retry", normalized_objective="Retry",
            request_kind="single_action",
            subtasks=(Subtask("s1", "Read", "flaky_read", {}, (), idempotent=True, max_retries=1),),
        )
        r_ok = coord.execute_task(t_ok)
        self.assertEqual(r_ok.outcome, OutcomeStatus.SUCCESS)
        self.assertEqual(attempts["idem"], 2)

        t_no = StructuredTask(
            task_id="t_noretry", original_objective="No retry", normalized_objective="No retry",
            request_kind="single_action",
            subtasks=(Subtask("s1", "Write", "fail_once", {}, (), idempotent=False, max_retries=2),),
        )
        r_no = coord.execute_task(t_no)
        self.assertEqual(r_no.outcome, OutcomeStatus.FAILED)
        self.assertEqual(attempts["once"], 1)

    def test_replanning_preserves_completed_steps(self):
        calls = []
        self._register("step_one", lambda: (calls.append("s1"), {"ok": True})[1])
        self._register("bad_step", lambda: (_ for _ in ()).throw(RuntimeError("boom")))
        self._register("fallback_step", lambda: (calls.append("fallback"), {"ok": True})[1])
        task = StructuredTask(
            task_id="t_replan", original_objective="Do work", normalized_objective="Do work",
            request_kind="multi_step",
            subtasks=(
                Subtask("s1", "One", "step_one", {}, (), idempotent=False),
                Subtask("s2", "Two", "bad_step", {}, ("s1",), idempotent=False),
            ),
        )

        def replan(current_task, records):
            return StructuredTask(
                task_id=current_task.task_id,
                original_objective=current_task.original_objective,
                normalized_objective=current_task.normalized_objective,
                request_kind="multi_step",
                subtasks=(
                    Subtask("s1", "One", "step_one", {}, (), idempotent=False),
                    Subtask("s2b", "Fallback", "fallback_step", {}, ("s1",), idempotent=False),
                ),
            )

        coord = TaskCoordinator(self.action_engine, self.permissions, self.verifier, self.store, max_replans=1)
        report = coord.execute_task(task, replan_fn=replan)
        self.assertEqual(report.outcome, OutcomeStatus.PARTIAL)
        self.assertEqual(report.task.get_subtask("s1").status, "completed")
        self.assertEqual(report.task.get_subtask("s2").status, "failed")
        self.assertEqual(report.task.get_subtask("s2b").status, "completed")
        self.assertEqual(calls, ["s1", "fallback"])

    def test_conditional_failure_branch_runs_and_cyclic_replan_rejected(self):
        ran = []
        self._register("fail_primary", lambda: (_ for _ in ()).throw(RuntimeError("primary down")))
        self._register("recover_step", lambda: (ran.append("recovered"), {"ok": True})[1])
        task = StructuredTask(
            task_id="t_cond_fail", original_objective="Fallback", normalized_objective="Fallback",
            request_kind="conditional",
            subtasks=(
                Subtask("s1", "Primary", "fail_primary", {}, ()),
                Subtask("s2", "Recover", "recover_step", {}, ("s1",), condition="s1:failed"),
            ),
        )
        coord = TaskCoordinator(self.action_engine, self.permissions, self.verifier, self.store)
        report = coord.execute_task(task)
        self.assertEqual(ran, ["recovered"])
        self.assertEqual(report.task.get_subtask("s1").status, "failed")
        self.assertEqual(report.task.get_subtask("s2").status, "completed")
        self.assertEqual(report.outcome, OutcomeStatus.PARTIAL)

        # Cyclic replan must be rejected without corrupting task state.
        t_cyc = StructuredTask(
            task_id="t_cyc_replan", original_objective="Replan", normalized_objective="Replan",
            request_kind="multi_step",
            subtasks=(Subtask("s1", "Fail", "fail_primary", {}, ()),),
        )

        def bad_replan(current_task, records):
            return StructuredTask(
                task_id=current_task.task_id, original_objective="x", normalized_objective="x",
                request_kind="multi_step",
                subtasks=(
                    Subtask("a", "A", "recover_step", {}, ("b",)),
                    Subtask("b", "B", "recover_step", {}, ("a",)),
                ),
            )

        r_cyc = coord.execute_task(t_cyc, replan_fn=bad_replan)
        self.assertEqual([s.subtask_id for s in r_cyc.task.subtasks], ["s1"])
        self.assertEqual(r_cyc.outcome, OutcomeStatus.FAILED)

    def test_parallel_worker_exception_handled_safely(self):
        self._register("ok_read", lambda: {"ok": True})
        self._register("bad_read", lambda: {"ok": True})
        task = StructuredTask(
            task_id="t_par_exc", original_objective="Par", normalized_objective="Par",
            request_kind="multi_step",
            subtasks=(
                Subtask("s1", "OK", "ok_read", {}, (), idempotent=True),
                Subtask("s2", "Boom", "bad_read", {}, (), idempotent=True),
            ),
        )
        coord = TaskCoordinator(self.action_engine, self.permissions, self.verifier, self.store)
        original_run = coord._run_one

        def flaky_run(t, sub, artifacts):
            if sub.subtask_id == "s2":
                raise TimeoutError("worker timed out")
            return original_run(t, sub, artifacts)

        with patch.object(coord, "_run_one", side_effect=flaky_run):
            report = coord.execute_task(task)
        self.assertEqual(report.outcome, OutcomeStatus.PARTIAL)
        self.assertEqual(report.task.get_subtask("s1").status, "completed")
        self.assertEqual(report.task.get_subtask("s2").status, "failed")
        self.assertEqual(report.task.get_subtask("s2").failure_kind, FailureKind.TIMEOUT.value)

    def test_authorization_denial_stops_and_never_replans(self):
        replan_called = []
        called = []
        self._register(
            "sensitive_op", lambda: called.append(True),
            level=PermissionLevel.RESTRICTED, risk=ActionRisk.HIGH,
        )
        task = StructuredTask(
            task_id="t_auth", original_objective="Sensitive", normalized_objective="Sensitive",
            request_kind="single_action",
            subtasks=(Subtask("s1", "Sensitive", "sensitive_op", {}, ()),),
        )
        coord = TaskCoordinator(self.action_engine, self.permissions, self.verifier, self.store)
        with patch.object(confirm, "ask", side_effect=AssertionError("voice used")), \
             patch("builtins.input", return_value="no"):
            report = coord.execute_task(task, replan_fn=lambda *a: replan_called.append(True))
        self.assertEqual(report.outcome, OutcomeStatus.FAILED)
        self.assertEqual(called, [])
        self.assertEqual(replan_called, [])
        self.assertEqual(report.records[0]["failure_kind"], FailureKind.AUTHORIZATION.value)


class VerificationTests(unittest.TestCase):
    def test_verified_success_failure_partial_unknown_and_verifier_error(self):
        from tools.action_engine import ActionResult
        verifier = ResultVerifier()
        self.assertEqual(
            verifier.verify("t", {}, ActionResult.ok({"verified": True})).status,
            OutcomeStatus.SUCCESS,
        )
        self.assertEqual(
            verifier.verify("t", {}, ActionResult.ok({"verified": False, "verification_note": "unverified"})).status,
            OutcomeStatus.UNKNOWN,
        )
        self.assertEqual(
            verifier.verify("t", {}, ActionResult.ok({"saved_to_disk": False}), criteria="save to disk").status,
            OutcomeStatus.PARTIAL,
        )
        self.assertEqual(
            verifier.verify("t", {}, ActionResult.err(
                __import__("tools.action_engine", fromlist=["ExecutionStatus"]).ExecutionStatus.FAILED, "err"
            )).status,
            OutcomeStatus.FAILED,
        )
        verifier.register("broken", lambda a, r: (_ for _ in ()).throw(RuntimeError("check failed")))
        self.assertEqual(
            verifier.verify("broken", {}, ActionResult.ok({"ok": True})).status,
            OutcomeStatus.UNKNOWN,
        )


class PersistenceAndRecoveryTests(unittest.TestCase):
    def test_encrypted_task_store_round_trip_and_restart_recovery(self):
        cipher = Fernet(Fernet.generate_key())
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            audit_path, store, registry, policy, perms, ae, verifier = _make_stack(
                root,
                encrypt=lambda s: cipher.encrypt(s.encode("utf-8")),
                decrypt=lambda b: cipher.decrypt(b).decode("utf-8"),
            )
            with patch.object(audit, "AUDIT_PATH", audit_path):
                task = StructuredTask(
                    task_id="persist1",
                    original_objective="Find then send",
                    normalized_objective="Find then send",
                    request_kind="multi_step",
                    status="running",
                    provenance="voice",
                    subtasks=(
                        Subtask("s1", "Find", "find_doc", {}, (), idempotent=True, status="completed", result_data={"doc": "secret-draft"}),
                        Subtask("s2", "Write", "write_doc", {}, ("s1",), idempotent=False, status="running"),
                    ),
                )
                store.save_task(task)
                raw_bytes = (root / "task-state.db").read_bytes()
                self.assertNotIn(b"secret-draft", raw_bytes)

                # Simulate restart: new TaskStore instance recovers interrupted task.
                reopened = TaskStore(
                    root / "task-state.db",
                    encrypt=lambda s: cipher.encrypt(s.encode("utf-8")),
                    decrypt=lambda b: cipher.decrypt(b).decode("utf-8"),
                )
                self.assertEqual(reopened.mark_interrupted_running_tasks(), 1)
                loaded = reopened.get_task("persist1")
                self.assertEqual(loaded.status, "interrupted")
                self.assertEqual(loaded.get_subtask("s1").status, "completed")
                self.assertEqual(loaded.get_subtask("s2").status, "unknown")

                # Resuming must NOT repeat completed s1 or blind-retry unknown non-idempotent s2.
                calls = []
                registry.register(ToolDefinition("find_doc", "find", {"type": "object", "properties": {}, "required": []}, lambda: calls.append("s1"), PermissionLevel.SAFE))
                registry.register(ToolDefinition("write_doc", "write", {"type": "object", "properties": {}, "required": []}, lambda: calls.append("s2"), PermissionLevel.SAFE))
                engine = IntelligenceEngine(FakeClient(), registry, ae, perms, task_store=reopened, verifier=verifier)
                resumed = engine.resume_task("persist1")
                self.assertEqual(resumed.outcome, OutcomeStatus.REQUIRES_USER_INPUT.value)
                self.assertEqual(calls, [])

    def test_task_store_fail_closed_encryption_and_corruption_handling(self):
        import sqlite3
        import stat
        cipher = Fernet(Fernet.generate_key())
        other_cipher = Fernet(Fernet.generate_key())
        secret = "SUPER-SECRET-TOKEN-999"

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            audit_path = root / "security-events.jsonl"
            db_path = root / "task-state.db"

            with patch.object(audit, "AUDIT_PATH", audit_path):
                # Missing cipher fails closed by default.
                with self.assertRaises(RuntimeError):
                    TaskStore(db_path)

                # Partial cipher rejected.
                with self.assertRaises(ValueError):
                    TaskStore(db_path, encrypt=lambda s: s.encode("utf-8"))

                # Symlink DB path rejected.
                link_path = root / "link.db"
                link_path.symlink_to(db_path)
                with self.assertRaises((OSError, RuntimeError)):
                    TaskStore(
                        link_path,
                        encrypt=lambda s: cipher.encrypt(s.encode("utf-8")),
                        decrypt=lambda b: cipher.decrypt(b).decode("utf-8"),
                    )

                # Real encrypted store sets 0o600 permissions.
                store = TaskStore(
                    db_path,
                    encrypt=lambda s: cipher.encrypt(s.encode("utf-8")),
                    decrypt=lambda b: cipher.decrypt(b).decode("utf-8"),
                )
                self.assertEqual(stat.S_IMODE(db_path.stat().st_mode), 0o600)

                task = StructuredTask(
                    task_id="enc1", original_objective=secret, normalized_objective=secret,
                    request_kind="single_action",
                    subtasks=(Subtask("s1", "Do", "op", {"secret": secret}, ()),),
                )
                store.save_task(task)
                self.assertNotIn(secret.encode("utf-8"), db_path.read_bytes())

                # Encryption failure blocks write and preserves existing encrypted record.
                failing = TaskStore(
                    db_path,
                    encrypt=lambda s: (_ for _ in ()).throw(RuntimeError("keychain locked")),
                    decrypt=lambda b: cipher.decrypt(b).decode("utf-8"),
                )
                with self.assertRaises(RuntimeError) as ctx:
                    failing.save_task(task)
                self.assertNotIn(secret, str(ctx.exception))
                self.assertEqual(store.get_task("enc1").original_objective, secret)

                # Wrong key / decryption failure raises sanitized error and audits.
                wrong = TaskStore(
                    db_path,
                    encrypt=lambda s: other_cipher.encrypt(s.encode("utf-8")),
                    decrypt=lambda b: other_cipher.decrypt(b).decode("utf-8"),
                )
                with self.assertRaises(RuntimeError) as ctx:
                    wrong.get_task("enc1")
                self.assertNotIn(secret, str(ctx.exception))

                # Corrupted ciphertext fails closed (never returns empty/valid task).
                with sqlite3.connect(db_path) as conn:
                    conn.execute("UPDATE task_runs SET payload = ? WHERE task_id = ?", (b"corrupted", "enc1"))
                    conn.commit()
                with self.assertRaises(RuntimeError):
                    store.get_task("enc1")

                # No sensitive plaintext in audit logs.
                audit_text = audit_path.read_text(encoding="utf-8")
                self.assertNotIn(secret, audit_text)
                self.assertIn("task_state_decrypt_failed", audit_text)
                self.assertIn("task_state_encrypt_failed", audit_text)


class ContextAndParityTests(unittest.TestCase):
    def test_followup_context_passed_and_voice_text_share_engine(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            audit_path, store, registry, policy, perms, ae, verifier = _make_stack(root)
            registry.register(ToolDefinition(
                "find_doc", "Find doc",
                {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
                lambda query: {"doc_id": "d42", "title": "Project Plan"},
                PermissionLevel.SAFE,
            ))
            client = FakeClient([
                json.dumps({
                    "type": "tool_plan",
                    "subtasks": [{"id": "s1", "tool": "find_doc", "arguments": {"query": "yesterday"}, "idempotent": True}],
                }),
                json.dumps({"type": "response", "response": "Found Project Plan."}),
                json.dumps({"type": "response", "response": "Summarized Project Plan."}),
            ])
            core = SHWANCore(ollama_client=client, policy=policy, task_store=store, verifier=verifier)
            core.registry.register(registry.get("find_doc"))
            with patch.object(audit, "AUDIT_PATH", audit_path):
                first = core.process_message("Find the document I worked on yesterday.", [], provenance="voice")
                self.assertTrue(first.success)
                self.assertEqual(store.get_task(first.task_id).provenance, "voice")

                # Follow-up turn receives session context containing doc_id without saving personal memory.
                second = core.process_message("Summarize it.", [], provenance="text")
                self.assertTrue(second.success)
                system_prompt = client.json_calls[-1][0]["content"]
                self.assertIn("Project Plan", system_prompt)
                self.assertIn("d42", system_prompt)


class ResourceAwareRoutingTests(unittest.TestCase):
    def test_prefers_local_downgrades_on_low_ram_and_handles_missing_model(self):
        with tempfile.TemporaryDirectory() as folder:
            audit_path = Path(folder) / "events.jsonl"
            with patch.object(audit, "AUDIT_PATH", audit_path), \
                 patch.dict(os.environ, {"SHWAN_MIN_HEAVY_RAM_GB": "6.0"}, clear=False):
                low = model_router.select_model(
                    "Analyze the multi-step architecture deeply",
                    free_ram_gb=2.0,
                )
                self.assertTrue(low["local"])
                self.assertTrue(low["downgraded_for_ram"])
                self.assertEqual(low["role"], "fast")
                self.assertEqual(low["reason"], "low_ram_fallback")

                fallback = model_router.select_model(
                    "Analyze the multi-step architecture deeply",
                    free_ram_gb=12.0,
                    available_models=["llama3.2:3b"],
                )
                self.assertEqual(fallback["role"], "fast")
                self.assertEqual(fallback["reason"], "model_unavailable_fallback")

            # Prompt text must never appear in routing audit events.
            raw = audit_path.read_text(encoding="utf-8")
            self.assertNotIn("Analyze the multi-step", raw)

    def test_external_providers_blocked_by_default_and_no_cloud_voice(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("SHWAN_ALLOW_EXTERNAL_MODELS", None)
            os.environ.pop("SHWAN_EXTERNAL_PROVIDERS", None)
            self.assertFalse(model_router.external_provider_allowed("openai"))
            self.assertFalse(model_router.cloud_voice_allowed())

        with patch.dict(os.environ, {
            "SHWAN_ALLOW_EXTERNAL_MODELS": "on",
            "SHWAN_EXTERNAL_PROVIDERS": "openai",
            "SHWAN_ALLOW_EXTERNAL_PRIVATE_CONTEXT": "off",
        }, clear=False):
            self.assertTrue(model_router.external_provider_allowed("openai", includes_private_context=False))
            self.assertFalse(model_router.external_provider_allowed("openai", includes_private_context=True))
            self.assertFalse(model_router.external_provider_allowed("other"))
            self.assertFalse(model_router.cloud_voice_allowed())


if __name__ == "__main__":
    unittest.main()
