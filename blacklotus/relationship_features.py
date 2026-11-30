"""Causal sender–recipient signals from canonically replayed payments."""

import math
from bisect import bisect_left, insort_right
from collections import defaultdict
from datetime import timedelta


PAIR_LOOKBACK = timedelta(days=30)
INBOUND_WINDOW = timedelta(minutes=15)
MIN_SENDER_HISTORY = 3


def has_prior_event(times, start, end):
    """Return whether a sorted event history intersects [start, end)."""
    index = bisect_left(times, start)
    return index < len(times) and times[index] < end


class RelationshipHistory:
    def __init__(self):
        self._sender_events = defaultdict(list)
        self._pair_events = defaultdict(list)
        self._recipient_events = defaultdict(list)

    def observe(self, operation):
        sender, receiver, now = operation.sender, operation.receiver, operation.event_at
        if not sender or not receiver.startswith(("u_", "ext_")) or sender == receiver:
            return (math.nan,) * 4

        older = now - PAIR_LOOKBACK
        window_start = now - INBOUND_WINDOW
        sender_events = self._sender_events[sender]
        pair_events = self._pair_events[(sender, receiver)]
        inbound = self._recipient_events[receiver]

        known = has_prior_event(pair_events, older, now)
        prior_count = bisect_left(sender_events, now) - bisect_left(sender_events, older)
        novel = 0.0 if known else 1.0 if prior_count >= MIN_SENDER_HISTORY else math.nan
        share = operation.balance_share
        novel_share = novel * min(share, 1.0) if share is not None and math.isfinite(share) else math.nan

        start = bisect_left(inbound, (window_start,))
        stop = bisect_left(inbound, (now,))
        recent_senders = {past_sender for _, past_sender in inbound[start:stop]}
        new_senders = sum(
            not has_prior_event(self._pair_events[(past_sender, receiver)], older, window_start)
            for past_sender in recent_senders
        )
        new_share = new_senders / len(recent_senders) if recent_senders else math.nan

        insort_right(sender_events, now)
        insort_right(pair_events, now)
        insort_right(inbound, (now, sender))
        return novel, novel_share, new_senders, new_share
