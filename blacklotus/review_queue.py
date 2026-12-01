"""Online review admissions and dispatch, using the Moscow calendar."""

import math
from bisect import bisect_right
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, time
from enum import StrEnum
from heapq import heappop, heappush
from statistics import median

from .baseline import MSK, REVIEW_LIMIT


class Status(StrEnum):
    BELOW = "below_threshold"
    ADMITTED = "admitted"
    RESERVED = "skipped_under_load"
    OVER_LIMIT = "over_limit"


@dataclass(frozen=True, slots=True)
class Arrival:
    record_id: str
    canonical_id: str
    received_at: datetime
    score: float


@dataclass(frozen=True, slots=True)
class LoadForecast:
    """Local arrival times of ordinary candidates, one sorted sequence per full historical day."""

    daily_times: tuple[tuple[time, ...], ...]

    def __post_init__(self):
        if not self.daily_times or any(tuple(sorted(day)) != day for day in self.daily_times):
            raise ValueError("Для прогноза нужны полные дни со временем кандидатов в порядке поступления")

    def expected_after(self, local_time):
        return median(len(times) - bisect_right(times, local_time) for times in self.daily_times)


@dataclass(frozen=True, slots=True)
class Policy:
    normal: float
    strict: float | None
    forecast: LoadForecast

    def __post_init__(self):
        if not math.isfinite(self.normal):
            raise ValueError("Обычный порог должен быть конечным")
        if self.strict is not None and not self.normal < self.strict < math.inf:
            raise ValueError("Строгий порог должен быть конечным и выше обычного")


@dataclass(frozen=True, slots=True)
class Admission:
    original: Arrival
    status: Status
    places_before: int
    expected_after: float
    threshold: float

    @property
    def payment_action(self):
        return "hold_for_review" if self.status == Status.ADMITTED else "pass"


class AnalystQueue:
    """A place is booked on admission. An analyst can claim only a pending case for that day."""

    def __init__(self, policy, limit=REVIEW_LIMIT):
        if not isinstance(limit, int) or not 1 <= limit <= REVIEW_LIMIT:
            raise ValueError(f"Дневной лимит должен быть от 1 до {REVIEW_LIMIT}")
        self.policy = policy
        self.limit = limit
        self.decisions: dict[str, Admission] = {}
        self.unclaimed_at_close: set[str] = set()
        self._used = 0
        self._pending = []
        self._last_time = None

    def _advance(self, instant):
        if instant.utcoffset() is None:
            raise ValueError("У времени поступления должен быть часовой пояс")
        if self._last_time is not None and instant < self._last_time:
            raise ValueError("События очереди должны идти по времени поступления")
        local = instant.astimezone(MSK)
        if self._last_time is not None and local.date() != self._last_time.date():
            self.unclaimed_at_close.update(key for _, _, key in self._pending)
            self._pending.clear()
            self._used = 0
        self._last_time = local
        return local

    def offer(self, arrival):
        original = self.decisions.get(arrival.canonical_id)
        if not arrival.record_id or (original is None and arrival.record_id != arrival.canonical_id):
            raise ValueError("Для повтора нужна сохранённая запись исходной операции")
        if original is not None and arrival.received_at.utcoffset() is not None:
            if arrival.received_at < original.original.received_at:
                raise ValueError("Повтор датирован раньше исходной операции")
            if arrival.received_at <= self._last_time:
                return original  # Idempotent retry of an already processed Kafka timestamp.
        if original is None and not math.isfinite(arrival.score):
            raise ValueError("Для решения нужен конечный скор")
        local = self._advance(arrival.received_at)
        if original is not None:
            return original
        places = self.limit - self._used
        expected = self.policy.forecast.expected_after(local.time())
        threshold = self.policy.normal
        if self.policy.strict is not None and 0 < places < expected:
            threshold = self.policy.strict

        if arrival.score < self.policy.normal:
            status = Status.BELOW
        elif places == 0:
            status = Status.OVER_LIMIT
        elif arrival.score < threshold:
            status = Status.RESERVED
        else:
            status = Status.ADMITTED
            priority = -arrival.score if self.policy.strict is not None else 0.0
            heappush(self._pending, (priority, self._used, arrival.canonical_id))
            self._used += 1

        decision = Admission(arrival, status, places, expected, threshold)
        self.decisions[arrival.canonical_id] = decision
        return decision

    def take_next(self, now):
        """Claim one already admitted case. Taking it does not charge a second place."""
        self._advance(now)
        if self._pending:
            _, _, key = heappop(self._pending)
            return self.decisions[key]
        return None


@dataclass(frozen=True, slots=True)
class Review:
    rank: int
    taken_at: datetime


@dataclass(slots=True)
class ReplayResult:
    decisions: dict[str, Admission]
    reviews: dict[str, Review]


def replay(arrivals, policy, limit=REVIEW_LIMIT, *, switch_on=None):
    """Model analysts claiming the waiting batch at each Moscow hour's end."""
    queue = AnalystQueue(policy, limit)
    reviews = {}
    day_ranks = Counter()

    def drain(at):
        while (decision := queue.take_next(at)) is not None:
            day_ranks[at.date()] += 1
            reviews[decision.original.canonical_id] = Review(day_ranks[at.date()], at)

    batch_end = None
    for arrival in arrivals:
        if batch_end is None or arrival.received_at > batch_end:
            if batch_end is not None:
                drain(batch_end)
            batch_end = arrival.received_at.astimezone(MSK).replace(minute=59, second=59, microsecond=999999)
        if switch_on is not None and arrival.record_id == switch_on[0]:
            # A new calibration takes effect on receipt, preserving today's bookings and pending cases.
            queue.policy = switch_on[1]
            switch_on = None
        queue.offer(arrival)
    if batch_end is not None:
        drain(batch_end)
    if queue.unclaimed_at_close:
        raise RuntimeError("В почасовой симуляции остались невыданные проверки прошлых суток")
    if switch_on is not None:
        raise ValueError("Запись перехода на обновлённый порог отсутствует в потоке")
    return ReplayResult(queue.decisions, reviews)
