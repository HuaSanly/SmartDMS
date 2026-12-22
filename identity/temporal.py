"""Optional consecutive confirmation; rejected observations clear stale identity."""
from .service import IdentityResult


class ConsecutiveConfirmation:
    def __init__(self, required: int):
        if required < 1:
            raise ValueError("required must be positive")
        self.required = required
        self.reset()

    def reset(self) -> None:
        self._candidate = None
        self._count = 0

    def update(self, result: IdentityResult) -> str | None:
        key = result.profile.user_id if result.status == "matched" and result.profile else None
        if key is None:
            self.reset()
            return None
        if key == self._candidate:
            self._count += 1
        else:
            self._candidate = key
            self._count = 1
        return key if self._count >= self.required else None
