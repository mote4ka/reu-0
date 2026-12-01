"""Causal features for payer–recipient pairs, first payers, and two-hop transfers."""

import math
from bisect import bisect_left, insort_right
from collections import defaultdict
from datetime import timedelta
from operator import itemgetter


PAIR_LOOKBACK = timedelta(days=30)
INBOUND_WINDOW = timedelta(hours=1)
CHAIN_WINDOW = timedelta(minutes=30)
MIN_SENDER_HISTORY = 3
ACCOUNTS = ("u_", "ext_")
BY_TIME = itemgetter(0)
RELATIONSHIP_GROUPS = {
    "pair": ("pair_transfers_30d", "pair_last_transfer_hours", "sender_operations_30d",
             "sender_observed_history_days", "new_recipient_30d"),
    "first_senders": ("recipient_first_senders_60m", "recipient_expected_first_senders_60m",
                      "recipient_first_senders_burst_60m"),
    "chain": ("chain_sources_30m", "chain_latest_inbound_minutes", "chain_outbound_to_inbound_sum",
              "chain_closest_amount_log_ratio"),
}


def is_transfer(operation):
    return (operation.identity_fields[3] == "transfer" and operation.sender.startswith(ACCOUNTS)
            and operation.receiver.startswith(ACCOUNTS) and operation.sender != operation.receiver)


def first_senders(inbound, now):
    start = bisect_left(inbound, now - PAIR_LOOKBACK, key=BY_TIME)
    boundary = now - INBOUND_WINDOW
    cut = bisect_left(inbound, boundary, lo=start, key=BY_TIME)
    end = bisect_left(inbound, now, lo=cut, key=BY_TIME)
    familiar = {sender for _, sender, _ in inbound[start:cut]}
    recent = {sender for _, sender, _ in inbound[cut:end]}
    count = len(recent - familiar)
    if cut - start < MIN_SENDER_HISTORY:
        return count, math.nan, math.nan

    hours = (boundary - inbound[start][0]) / INBOUND_WINDOW
    expected = (len(familiar) + 1) / (hours + 24)
    return count, expected, math.log1p(count / expected)


def transfer_chain(inbound, current):
    now = current.event_at
    start = bisect_left(inbound, now - CHAIN_WINDOW, key=BY_TIME)
    end = bisect_left(inbound, now, lo=start, key=BY_TIME)
    # A → B → A is a return to the source. Keep a distinct third node here.
    upstream = [entry for entry in inbound[start:end] if entry[1] != current.receiver]
    if not upstream:
        return 0, math.nan, math.nan, math.nan

    sources = len({sender for _, sender, _ in upstream})
    minutes = (now - upstream[-1][0]).total_seconds() / 60
    amounts = [amount for _, _, amount in upstream if amount is not None]
    if not amounts or current.amount_rub is None:
        return sources, minutes, math.nan, math.nan
    amount = current.amount_rub
    return sources, minutes, amount / sum(amounts), min(abs(math.log(amount / value)) for value in amounts)


class RelationshipHistory:
    """Observe canonical operations in arrival order, using strictly earlier event times."""

    def __init__(self):
        self.sender_events = defaultdict(list)
        self.pair_events = defaultdict(list)
        self.recipient_events = defaultdict(list)

    def observe(self, operation):
        sender, receiver, now = operation.sender, operation.receiver, operation.event_at
        outgoing = self.sender_events[sender] if sender.startswith(ACCOUNTS) else None
        if not is_transfer(operation):
            if outgoing is not None:
                insort_right(outgoing, now)
            return tuple((math.nan,) * len(features) for features in RELATIONSHIP_GROUPS.values())

        oldest = now - PAIR_LOOKBACK
        sender_start = bisect_left(outgoing, oldest)
        sender_count = bisect_left(outgoing, now, lo=sender_start) - sender_start
        visible_days = (now - outgoing[sender_start]).total_seconds() / 86400 if sender_count else math.nan
        pair = self.pair_events[sender, receiver]
        start = bisect_left(pair, oldest)
        end = bisect_left(pair, now, lo=start)
        count = end - start
        hours = (now - pair[end - 1]).total_seconds() / 3600 if count else math.nan
        new = 0 if count else 1 if sender_count >= MIN_SENDER_HISTORY else math.nan
        incoming = self.recipient_events[receiver]

        result = ((count, hours, sender_count, visible_days, new),
                  first_senders(incoming, now),
                  transfer_chain(self.recipient_events.get(sender, ()), operation))
        insort_right(outgoing, now)
        insort_right(pair, now)
        insort_right(incoming, (now, sender, operation.amount_rub), key=BY_TIME)
        return result
