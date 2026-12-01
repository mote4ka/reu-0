"""Causal velocity feature for a sender's short-term payment activity."""

import math
from bisect import bisect_left, insort_right
from collections import defaultdict
from datetime import timedelta


RECENT_WINDOW = timedelta(minutes=5)
HISTORY_WINDOW = timedelta(days=28)
MIN_OLDER_EVENTS = 3
PRIOR_EXPOSURE = timedelta(days=1)
PRIOR_EVENTS = 1


class SenderVelocity:
    """Observe canonical operations in arrival order, using earlier event times."""

    def __init__(self, recent_window=RECENT_WINDOW):
        if not timedelta(0) < recent_window < HISTORY_WINDOW:
            raise ValueError("The recent window must be positive and shorter than the history.")
        self.recent_window = recent_window
        self._events = defaultdict(list)

    def observe(self, sender, event_at):
        personal, _ = self.observe_scores(sender, event_at)
        return personal

    def observe_scores(self, sender, event_at):
        """Return (established, sparse) deviances, then append this canonical event once."""
        if not sender:
            return math.nan, math.nan

        history = self._events[sender]
        boundary = event_at - self.recent_window
        start = event_at - HISTORY_WINDOW
        old_start = bisect_left(history, start)
        recent_start = bisect_left(history, boundary, lo=old_start)
        end = bisect_left(history, event_at, lo=recent_start)
        older_count = recent_start - old_start
        # Exposure starts at the first event already known to precede the recent window.
        # A first payment (or only very recent history) starts with one prior event/day.
        exposure = boundary - max(start, history[0]) if recent_start else timedelta(0)
        expected = (older_count + PRIOR_EVENTS) * (self.recent_window / (exposure + PRIOR_EXPOSURE))
        count = end - recent_start
        if count == 0:
            score = -math.sqrt(2 * expected)
        else:
            deviance = 2 * (count * math.log(count / expected) - count + expected)
            score = math.copysign(math.sqrt(max(deviance, 0.0)), count - expected)

        insort_right(history, event_at)
        return (score, math.nan) if older_count >= MIN_OLDER_EVENTS else (math.nan, score)
