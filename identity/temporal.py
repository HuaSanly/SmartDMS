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


class IdentityGate:
    """Require two adjacent matches to switch away from the last driver."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.confirmed = None
        self.candidate = None

    def update(self, identity, timestamp):
        profile = identity.profile if identity and identity.status == "matched" else None
        if profile is None:
            self.candidate = None
            return None, False
        user_id = profile.user_id
        if self.confirmed is None or self.confirmed == user_id:
            self.confirmed = user_id
            self.candidate = None
            return identity, False
        if self.candidate is not None:
            candidate_id, candidate_at = self.candidate
            if user_id == candidate_id and timestamp - candidate_at <= 0.5:
                self.confirmed = user_id
                self.candidate = None
                return identity, True
        self.candidate = (user_id, timestamp)
        return None, False
