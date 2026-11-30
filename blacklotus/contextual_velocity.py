"""Experience-based percentile for the sender's previous five-minute count."""

import math
from collections import Counter, defaultdict, deque
from datetime import timedelta
from itertools import groupby

from .baseline import MSK


WINDOW = timedelta(days=28)
COHORT_WEIGHT = 10


def midrank(histogram, count):
    """Mass below count plus half the mass tied with it."""
    return sum(frequency for value, frequency in histogram.items() if value < count) + histogram[count] / 2


def contextual_percentiles(decisions, recent_counts):
    """Compare with prior complete Moscow days in the same channel and time bucket."""
    prior_days = deque()
    history = defaultdict(Counter)
    operations = zip(decisions, recent_counts, strict=True)
    day_key = lambda pair: pair[0].operation.received_at.astimezone(MSK).date()
    scores = []
    for day, group in groupby(operations, key=day_key):
        while prior_days and prior_days[0][0] < day - WINDOW:
            _, expired = prior_days.popleft()
            for key, counts in expired.items():
                history[key] -= counts
                if not history[key]:
                    del history[key]

        today = defaultdict(Counter)
        for decision, count in group:
            op = decision.operation
            if not op.sender or not math.isfinite(count):
                scores.append(math.nan)
                continue
            hour = op.received_at.astimezone(MSK).hour
            cohort = (op.channel, day.weekday() >= 5, hour // 4)
            personal = (*cohort, op.sender)
            cohort_counts = history.get(cohort, Counter())
            score = math.nan
            if cohort_counts:
                cohort_rank = (midrank(cohort_counts, count) + 1) / (cohort_counts.total() + 2)
                sender_counts = history.get(personal, Counter())
                score = (midrank(sender_counts, count) + COHORT_WEIGHT * cohort_rank) / (
                    sender_counts.total() + COHORT_WEIGHT
                )
            scores.append(score)
            today[cohort][count] += 1
            today[personal][count] += 1
        prior_days.append((day, today))
        for key, counts in today.items():
            history[key].update(counts)
    return scores
