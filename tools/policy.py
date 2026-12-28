"""Deterministic autonomy policy. Model output is never policy input."""

from dataclasses import dataclass
from enum import Enum
import json
import os
from pathlib import Path


POLICY_VERSION = "1"
POLICY_PATH = Path.home() / "Library" / "Application Support" / "SHWAN" / "policy.json"


class AutonomyMode(Enum):
    RESTRICTED = "restricted"
    CONTROLLED = "controlled"
    MAXIMUM = "maximum"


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
            mode = AutonomyMode.MAXIMUM
            try:
                saved = json.loads(self.path.read_text(encoding="utf-8"))
                mode = AutonomyMode(saved["mode"])
            except FileNotFoundError:
                pass
            except (KeyError, TypeError, ValueError, json.JSONDecodeError):
                mode = AutonomyMode.RESTRICTED
                from security.audit import record_security_event
                record_security_event("policy_load_failed", operation="autonomy_mode",
                                      decision="fallback_restricted",
                                      reason_code="invalid_policy_file",
                                      source="policy_loader", policy_mode=mode.value,
                                      policy_version=POLICY_VERSION)
        if not isinstance(mode, AutonomyMode):
            raise ValueError("Invalid autonomy mode.")
        self._mode = mode

    @property
    def mode(self):
        return self._mode

    def set_mode(self, mode, *, approved=False, source="user"):
        if approved is not True:
            raise PermissionError("Changing autonomy mode requires explicit confirmation.")
        if not isinstance(mode, AutonomyMode):
            raise ValueError("Invalid autonomy mode.")
        old = self._mode
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        temporary = self.path.with_suffix(self.path.suffix + ".tmp")
        descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump({"mode": mode.value, "policy_version": POLICY_VERSION}, stream,
                      sort_keys=True)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, self.path)
        self._mode = mode
        from security.audit import record_security_event
        record_security_event("policy_changed", operation="autonomy_mode",
                              decision="changed", reason_code=f"{old.value}_to_{mode.value}",
                              source=source, policy_mode=mode.value,
                              policy_version=POLICY_VERSION)

    def evaluate(self, risk):
        if not isinstance(risk, ActionRisk):
            raise ValueError("Invalid action risk.")
        if risk is ActionRisk.LOW:
            return PolicyDecision(True, False, False, self._mode, risk, "low_risk")
        if risk is ActionRisk.HIGH:
            return PolicyDecision(False, True, True, self._mode, risk, "high_risk_confirmation")
        if self._mode is AutonomyMode.MAXIMUM:
            return PolicyDecision(True, False, False, self._mode, risk, "maximum_mode_moderate_risk")
        if self._mode is AutonomyMode.CONTROLLED:
            return PolicyDecision(False, True, False, self._mode, risk, "controlled_mode_approval")
        return PolicyDecision(False, True, True, self._mode, risk, "restricted_mode_strong_confirmation")

