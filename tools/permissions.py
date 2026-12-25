
from enum import Enum
from dataclasses import dataclass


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

    def evaluate(self, permission_level: PermissionLevel):

        if not isinstance(permission_level, PermissionLevel):
            raise ValueError("Invalid permission level.")

        if permission_level == PermissionLevel.SAFE:

            return PermissionDecision(
                status=PermissionStatus.ALLOWED,
                message="This action is permitted by policy."
            )

        if permission_level == PermissionLevel.RESTRICTED:

            return PermissionDecision(
                status=PermissionStatus.REQUIRES_APPROVAL,
                message="This action requires user approval."
            )

        if permission_level == PermissionLevel.SENSITIVE:

            return PermissionDecision(
                status=PermissionStatus.REQUIRES_STRONG_CONFIRMATION,
                message="This action requires stronger user confirmation."
            )

