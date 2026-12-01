"""Current payment fields and the sender's history as visible on receipt."""

import math
from bisect import bisect_left, insort_right
from collections import defaultdict
from datetime import timedelta
from operator import itemgetter

from .baseline import MSK, currency_code, number, text_key


class PaymentContext:
    def __init__(self):
        self.history = defaultdict(list)

    def observe(self, op, raw):
        now = op.event_at
        local = now.astimezone(MSK)
        angle = math.tau * (local.hour + local.minute / 60) / 24
        balance = number(raw["sender_balance_before"])
        features = [math.sin(angle), math.cos(angle), float(local.weekday() >= 5),
                    math.log1p(balance) if balance is not None and balance > 0 else math.nan]
        history = self.history[op.sender] if op.sender else []
        time_key = itemgetter(0)
        end = bisect_left(history, now, key=time_key)
        start = bisect_left(history, now - timedelta(days=30), hi=end, key=time_key)
        past = history[start:end]
        features.append(math.log1p((now - past[-1][0]).total_seconds()) if past else math.nan)
        features.append(sum(city == op.city for _, city, _ in past) / len(past)
                        if past and op.city else math.nan)
        features.append(sum(channel == op.channel for _, _, channel in past) / len(past)
                        if past and op.channel else math.nan)
        if op.sender:
            insort_right(history, (now, op.city, op.channel), key=time_key)

        categories = (currency_code(raw["currency"], raw["amount"]) or "", text_key(raw["device_os"]),
                      op.city, op.receiver.partition("_")[0], text_key(raw["payment_comment"]))
        return features, categories
