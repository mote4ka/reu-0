"""Time-aware spending, venue familiarity, and incoming activity signals."""

import math
from bisect import bisect_left, insort_right
from collections import defaultdict
from datetime import timedelta
from operator import itemgetter
from statistics import median

from .baseline import WINDOW_60M
from .isolation_forest import WINDOW_5M


VENUE_LOOKBACK = timedelta(days=30)
INBOUND_LOOKBACK = timedelta(days=28)
VENUE_PREFIX = {"pos": "m_", "atm": "atm_"}
FEATURE_GROUPS = {
    "spend": ("outgoing_balance_share_5m", "outgoing_balance_share_60m"),
    "venue": (
        "previous_venue_visits_30d", "previous_channel_visits_30d", "amount_to_venue_median_30d",
        "previous_venue_group_visits_30d", "amount_to_venue_group_median_30d", "amount_to_channel_median_30d",
    ),
    "inbound": ("recipient_expected_senders_60m", "recipient_inbound_burst_60m"),
}
VENUE_ID_FEATURES = FEATURE_GROUPS["venue"][:3]
BY_TIME = itemgetter(0)


def venue_history(payments, now, amount):
    start = bisect_left(payments, now - VENUE_LOOKBACK, key=BY_TIME)
    stop = bisect_left(payments, now, lo=start, key=BY_TIME)
    amounts = [value for _, value in payments[start:stop] if value is not None]
    ratio = amount / median(amounts) if amount and len(amounts) >= 3 else math.nan
    insort_right(payments, (now, amount), key=BY_TIME)
    return stop - start, ratio


class BehaviorHistory:
    """Observe canonical operations in arrival order, using earlier event times."""

    def __init__(self):
        self.outgoing = defaultdict(list)
        self.venue_payments = defaultdict(list)
        self.venue_groups = defaultdict(list)
        self.channel_payments = defaultdict(list)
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

    def venue(self, operation, merchant_category):
        prefix = VENUE_PREFIX.get(operation.channel)
        if not prefix or not operation.sender:
            return (math.nan,) * len(FEATURE_GROUPS["venue"])
        now = operation.event_at
        amount = operation.amount_rub
        key = operation.sender, operation.channel
        channel_count, channel_ratio = venue_history(self.channel_payments[key], now, amount)
        visits = group_visits = relative = group_ratio = math.nan
        if operation.receiver.startswith(prefix):
            visits, relative = venue_history(self.venue_payments[operation.sender, operation.receiver], now, amount)
        group = merchant_category if operation.channel == "pos" else operation.city
        if group:
            group_visits, group_ratio = venue_history(self.venue_groups[*key, group], now, amount)
        return visits, channel_count, relative, group_visits, group_ratio, channel_ratio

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

    def observe(self, operation, merchant_category=""):
        return self.spending(operation), self.venue(operation, merchant_category), self.recipient_activity(operation)
