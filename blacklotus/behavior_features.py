"""Causal spending and incoming activity signals for the boosting candidate."""

import math
from bisect import bisect_left, insort_right
from collections import defaultdict
from datetime import timedelta
from operator import itemgetter

from .baseline import WINDOW_60M
from .isolation_forest import WINDOW_5M


INBOUND_LOOKBACK = timedelta(days=28)
SPEND_INBOUND_FEATURES = (
    "outgoing_balance_share_5m", "outgoing_balance_share_60m",
    "recipient_expected_senders_60m", "recipient_inbound_burst_60m",
)
BY_TIME = itemgetter(0)


class BehaviorHistory:
    """Observe canonical operations in arrival order, using earlier event times."""

    def __init__(self):
        self.outgoing = defaultdict(list)
        self.incoming = defaultdict(list)

    def spending(self, operation):
        if not operation.sender:
            return (math.nan, math.nan)
        now = operation.event_at
        past = self.outgoing[operation.sender]
        end = bisect_left(past, now, key=BY_TIME)
        amount = operation.amount_rub
        ratios = (math.nan, math.nan)
        if amount and operation.balance_share:
            balance = amount / operation.balance_share
            ratios = tuple(
                min(10, (amount + sum(value for _, value in past[
                    bisect_left(past, now - window, hi=end, key=BY_TIME):end
                ])) / balance)
                for window in (WINDOW_5M, WINDOW_60M)
            )
        if amount:
            insort_right(past, (now, amount), key=BY_TIME)
        return ratios

    def recipient_activity(self, operation):
        sender, receiver = operation.sender, operation.receiver
        if not sender or not receiver.startswith(("u_", "ext_")) or sender == receiver:
            return math.nan, math.nan
        now = operation.event_at
        boundary = now - WINDOW_60M
        earliest = now - INBOUND_LOOKBACK
        past = self.incoming[receiver]
        start = bisect_left(past, earliest, key=BY_TIME)
        recent_start = bisect_left(past, boundary, lo=start, key=BY_TIME)
        recent_end = bisect_left(past, now, lo=recent_start, key=BY_TIME)
        expected = burst = math.nan
        if recent_start - start >= 3:
            # Count a sender once per historical hour, matching the recent unique-sender count.
            historical_senders = {
                ((boundary - instant - timedelta.resolution) // WINDOW_60M, previous_sender)
                for instant, previous_sender in past[start:recent_start]
            }
            observed_hours = (boundary - max(earliest, past[0][0])) / WINDOW_60M
            expected = (len(historical_senders) + 1) / (observed_hours + 24)
            recent = len({previous_sender for _, previous_sender in past[recent_start:recent_end]})
            burst = math.log1p(recent / expected)
        insort_right(past, (now, sender), key=BY_TIME)
        return expected, burst
