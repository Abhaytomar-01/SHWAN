
from enum import Enum
from dataclasses import dataclass
from tools.policy import ActionRisk, AutonomyMode, AutonomyPolicy


# ==========================================
# PERMISSION LEVELS
# ==========================================

class PermissionLevel(Enum):

    SAFE = "safe"
    RESTRICTED = "restricted"
    SENSITIVE = "sensitive"


# ==========================================
# PERMISSION DECISIONS
# ==========================================

class PermissionStatus(Enum):

    ALLOWED = "allowed"
    REQUIRES_APPROVAL = "requires_approval"
    REQUIRES_STRONG_CONFIRMATION = "requires_strong_confirmation"


# ==========================================
# PERMISSION RESULT
# ==========================================

@dataclass(frozen=True)
class PermissionDecision:

    status: PermissionStatus
    message: str


# ==========================================
# PERMISSION MANAGER
# ==========================================

class PermissionManager:

    def __init__(self, policy=None):
        self.policy = policy or AutonomyPolicy(AutonomyMode.CONTROLLED)

    def evaluate(self, permission_level: PermissionLevel, risk=None, *, operation=None,
                 request_id=None):

        if not isinstance(permission_level, PermissionLevel):
            raise ValueError("Invalid permission level.")

        if risk is None:
            risk = {
                PermissionLevel.SAFE: ActionRisk.LOW,
                PermissionLevel.RESTRICTED: ActionRisk.MODERATE,
                PermissionLevel.SENSITIVE: ActionRisk.HIGH,
            }[permission_level]
        if not isinstance(risk, ActionRisk):
            raise ValueError("Invalid action risk.")
        minimum_risk = {
            PermissionLevel.SAFE: ActionRisk.LOW,
            PermissionLevel.RESTRICTED: ActionRisk.MODERATE,
            PermissionLevel.SENSITIVE: ActionRisk.HIGH,
        }[permission_level]
        rank = {ActionRisk.LOW: 0, ActionRisk.MODERATE: 1, ActionRisk.HIGH: 2}
        if rank[risk] < rank[minimum_risk]:
            risk = minimum_risk

        policy_decision = self.policy.evaluate(risk)
        from security.audit import record_security_event
        status = (
            "allowed" if policy_decision.allowed else
            "requires_strong_confirmation" if policy_decision.strong_confirmation else
            "requires_approval"
        )
        record_security_event(
            "policy_decision", operation=operation or "action_risk_assessment",
            request_id=request_id,
            decision=status, reason_code=policy_decision.reason_code,
            source="permission_manager", policy_mode=policy_decision.mode.value,
            policy_version=policy_decision.policy_version,
        )

        if policy_decision.allowed:

            return PermissionDecision(
                status=PermissionStatus.ALLOWED,
                message="This action is permitted by policy."
            )

        if policy_decision.strong_confirmation:

            return PermissionDecision(
                status=PermissionStatus.REQUIRES_STRONG_CONFIRMATION,
                message="This action requires stronger user confirmation."
            )

        return PermissionDecision(
            status=PermissionStatus.REQUIRES_APPROVAL,
            message="This action requires user approval."
        )

