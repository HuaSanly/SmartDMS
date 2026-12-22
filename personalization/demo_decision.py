"""Synthetic Decision output for the independent video replay."""


class DemoDecision:
    """Preserve one incident across a short missing interval and an escalation."""

    def __init__(self, event_type="fatigue"):
        self.event_type = event_type
        self.level = None
        self.start = None

    def evaluate(self, state):
        """Use the same evaluate(state) boundary as the public Decision slot."""
        if self.start is None:
            self.start = state["timestamp"]
        second = round(state["timestamp"] - self.start, 6)
        if 1.20 <= second < 1.35:
            return None
        if 1 <= second < 2.5:
            level = 1 if second < 1.5 else 2
            notify = self.level != level
            self.level = level
            return level, [self._event(level, should_notify=notify)]
        if self.level is not None:
            ended = self._event(self.level, ended=True)
            self.level = None
            return 0, [ended]
        return 0, []

    def _event(self, level, *, ended=False, should_notify=False):
        return {
            "event_id": "demo-event-1", "event_type": self.event_type, "level": level,
            "ended": ended, "should_notify": should_notify,
        }
