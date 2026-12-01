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

    def __init__(self, *, min_older_events=MIN_OLDER_EVENTS):
        if not isinstance(min_older_events, int) or min_older_events < 0:
            raise ValueError("min_older_events must be a nonnegative integer")
        self.min_older_events = min_older_events
        self._events = defaultdict(list)

    def observe(self, sender, event_at):
        if not sender:
            return math.nan

        history = self._events[sender]
        boundary = event_at - RECENT_WINDOW
        start = event_at - HISTORY_WINDOW
        old_start = bisect_left(history, start)
        recent_start = bisect_left(history, boundary, lo=old_start)
        end = bisect_left(history, event_at, lo=recent_start)
        older_count = recent_start - old_start
        score = math.nan
        if older_count >= self.min_older_events:
            exposure = max(boundary - max(start, history[0]), timedelta()) if history else timedelta()
            expected = (older_count + PRIOR_EVENTS) * (RECENT_WINDOW / (exposure + PRIOR_EXPOSURE))
            count = end - recent_start
            # Signed Poisson deviance measures deviation from the expected count.
            if count == 0:
                score = -math.sqrt(2 * expected)
            else:
                deviance = 2 * (count * math.log(count / expected) - count + expected)
                score = math.copysign(math.sqrt(max(deviance, 0.0)), count - expected)

        insort_right(history, event_at)
        return score
