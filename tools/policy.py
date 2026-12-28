"""Deterministic autonomy policy. Model output is never policy input."""

from dataclasses import dataclass
from enum import Enum
import json
import os
from pathlib import Path
import threading
from security.authorization import consume_authorization, request_user_approval
from security.audit import record_security_event


POLICY_VERSION = "1"
POLICY_PATH = Path.home() / "Library" / "Application Support" / "SHWAN" / "policy.json"


class AutonomyMode(Enum):
    RESTRICTED = "restricted"
    CONTROLLED = "controlled"
    MAXIMUM = "maximum"


# Safe default when no policy file exists yet:
# - LOW-risk read-only/local actions run automatically.
# - MODERATE-risk actions require explicit user approval.
# - HIGH-risk actions ALWAYS require strong typed CONFIRM.
# Missing configuration never silently grants MAXIMUM autonomy.
DEFAULT_AUTONOMY_MODE = AutonomyMode.CONTROLLED


class ActionRisk(Enum):
    LOW = "low"
    MODERATE = "moderate"
    HIGH = "high"


@dataclass(frozen=True)
class PolicyDecision:
    allowed: bool
    requires_approval: bool
    strong_confirmation: bool
    mode: AutonomyMode
    risk: ActionRisk
    reason_code: str
    policy_version: str = POLICY_VERSION


class AutonomyPolicy:
    """Classify registered action metadata using fixed, auditable rules."""

    def __init__(self, mode=None, *, path=None):
        self.path = Path(path) if path else POLICY_PATH
        if mode is None:
            mode = self._load_mode()
        if not isinstance(mode, AutonomyMode):
            raise ValueError("Invalid autonomy mode.")
        self._mode = mode
        self._lock = threading.RLock()

    def _load_mode(self):
        try:
            raw = self.path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return DEFAULT_AUTONOMY_MODE
        except (OSError, UnicodeDecodeError):
            record_security_event(
                "policy_load_failed", operation="autonomy_mode",
                decision="fallback_restricted",
                reason_code="unreadable_policy_file",
                source="policy_loader", policy_mode=AutonomyMode.RESTRICTED.value,
                policy_version=POLICY_VERSION,
            )
            return AutonomyMode.RESTRICTED

        try:
            saved = json.loads(raw)
            if not isinstance(saved, dict):
                raise ValueError("Policy configuration must be a JSON object.")
            version = saved.get("policy_version")
            if version is not None and str(version) != POLICY_VERSION:
                raise ValueError("Unsupported policy version.")
            raw_mode = saved["mode"]
            if not isinstance(raw_mode, str):
                raise ValueError("Policy mode must be a string.")
            return AutonomyMode(raw_mode)
        except (KeyError, TypeError, ValueError, json.JSONDecodeError):
            record_security_event(
                "policy_load_failed", operation="autonomy_mode",
                decision="fallback_restricted",
                reason_code="invalid_policy_file",
                source="policy_loader", policy_mode=AutonomyMode.RESTRICTED.value,
                policy_version=POLICY_VERSION,
            )
            return AutonomyMode.RESTRICTED

    @property
    def mode(self):
        with self._lock:
            return self._mode

    def request_mode_change(self, mode):
        if not isinstance(mode, AutonomyMode):
            raise ValueError("Invalid autonomy mode.")
        old = self.mode
        request = {"old_mode": old.value, "new_mode": mode.value}
        return request_user_approval(
            "policy_change", request,
            f"Changing autonomy from {old.value} to {mode.value} changes which actions may run automatically.",
            resource_id="autonomy-mode", strong=True, source="policy_change",
            policy_version=POLICY_VERSION,
        )

    def _write_config(self, mode):
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        temporary = self.path.with_suffix(self.path.suffix + ".tmp")
        descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump({"mode": mode.value, "policy_version": POLICY_VERSION}, stream,
                      sort_keys=True)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, self.path)
        directory_fd = os.open(self.path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)

    def set_mode(self, mode, *, authorization):
        if not isinstance(mode, AutonomyMode):
            raise ValueError("Invalid autonomy mode.")
        with self._lock:
            old = self._mode
            request = {"old_mode": old.value, "new_mode": mode.value}
            request_id = getattr(authorization, "request_id", None) if authorization is not None else None
            if not consume_authorization(
                authorization, "policy_change", request,
                resource_id="autonomy-mode",
                request_id=request_id,
                policy_version=POLICY_VERSION,
            ):
                record_security_event("authorization_denied", operation="policy_change",
                                      decision="denied", reason_code="invalid_grant",
                                      policy_mode=old.value, policy_version=POLICY_VERSION)
                raise PermissionError("A valid one-use policy authorization is required.")
            old_bytes = self.path.read_bytes() if self.path.exists() else None
            record_security_event("policy_change_started", operation="autonomy_mode",
                                  request_id=authorization.request_id,
                                  grant_id=authorization.grant_id, decision="pending",
                                  reason_code=f"{old.value}_to_{mode.value}",
                                  source=authorization.source, policy_mode=old.value,
                                  policy_version=POLICY_VERSION)
            try:
                self._write_config(mode)
                record_security_event("policy_changed", operation="autonomy_mode",
                                      request_id=authorization.request_id,
                                      grant_id=authorization.grant_id, decision="changed",
                                      reason_code=f"{old.value}_to_{mode.value}",
                                      source=authorization.source, policy_mode=mode.value,
                                      policy_version=POLICY_VERSION)
            except Exception:
                if old_bytes is None:
                    try:
                        self.path.unlink(missing_ok=True)
                    except OSError:
                        pass
                else:
                    rollback_path = self.path.with_suffix(self.path.suffix + ".rollback")
                    descriptor = os.open(rollback_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
                    with os.fdopen(descriptor, "wb") as stream:
                        stream.write(old_bytes)
                        stream.flush()
                        os.fsync(stream.fileno())
                    os.replace(rollback_path, self.path)
                raise
            self._mode = mode

    def evaluate(self, risk):
        if not isinstance(risk, ActionRisk):
            raise ValueError("Invalid action risk.")
        with self._lock:
            mode = self._mode
            if risk is ActionRisk.LOW:
                return PolicyDecision(True, False, False, mode, risk, "low_risk")
            if risk is ActionRisk.HIGH:
                return PolicyDecision(False, True, True, mode, risk, "high_risk_confirmation")
            if mode is AutonomyMode.MAXIMUM:
                return PolicyDecision(True, False, False, mode, risk, "maximum_mode_moderate_risk")
            if mode is AutonomyMode.CONTROLLED:
                return PolicyDecision(False, True, False, mode, risk, "controlled_mode_approval")
            return PolicyDecision(False, True, True, mode, risk, "restricted_mode_strong_confirmation")

