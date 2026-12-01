"""Replay controlled stream failures and verify the decisions that survive them."""

import json
import sqlite3
from collections import Counter
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

from .baseline import REVIEW_LIMIT, Replay
from .persistent_queue import PersistentAnalystQueue
from .review_queue import Arrival, LoadForecast, Policy, Status


def operation(key, event_at, received_at):
    return dict(record_id=key, transaction_id=key, timestamp=event_at.isoformat(),
                ingestion_time=received_at.isoformat(), sender_id="U_000001", receiver_id="U_000002",
                amount="3000", currency="RUB", sender_balance_before="10000", geolocation="Москва",
                channel="pos", transaction_type="payment", device_id_sender="device", merchant_category="")


def stream_scenarios():
    start = datetime(2026, 10, 10, 10, tzinfo=timezone.utc)
    late_reply = start + timedelta(minutes=1)
    audit = Counter()
    replay = Replay({"initial": [(late_reply, 0.99, "vendor")]})
    initial = operation("initial", start, start)
    decision = replay.process(initial, audit).decision
    no_vendor = Replay({}).process(initial, Counter()).decision
    assert decision == no_vendor and decision.features.vendor_score is None

    late_operation = operation("late", start - timedelta(minutes=2), start + timedelta(minutes=2))
    replay.process(late_operation, audit)
    copy = {**initial, "record_id": "copy", "ingestion_time": (start + timedelta(minutes=3)).isoformat()}
    duplicate = replay.process(copy, audit).decision
    upcoming = start + timedelta(minutes=4)
    following = replay.process(operation("following", upcoming, upcoming), audit).decision
    assert duplicate is decision and decision.features.sender_15m == 0
    assert following.features.sender_15m == 2 and audit["duplicate_records"] == 1
    return dict(late_vendor_used=decision.features.vendor_score is not None,
                timeout_fallback_rule_score=no_vendor.score, duplicate_keeps_original=duplicate is decision,
                sender_15m_at_initial=decision.features.sender_15m,
                sender_15m_after_late_operation=following.features.sender_15m, counters=dict(audit))


def queue_scenarios(path):
    start = datetime(2026, 10, 10, 20, 0, tzinfo=timezone.utc)
    policy = Policy(0.5, None, LoadForecast(((),)))
    queue = PersistentAnalystQueue(path, policy)
    first = Arrival("0", "0", start, 0.9)
    expected = queue.offer(first)
    taken_at = start + timedelta(seconds=1)
    assert queue.take_next(taken_at, request_id="worker-001") == expected
    first_after_restart = PersistentAnalystQueue(path, policy)
    assert first_after_restart.offer(first) == expected
    assert first_after_restart.take_next(taken_at, request_id="worker-001") == expected
    for i in range(1, REVIEW_LIMIT + 1):
        key = str(i)
        instant = start + timedelta(minutes=i)
        result = first_after_restart.offer(Arrival(key, key, instant, 0.9))
        assert result.status == (Status.ADMITTED if i < REVIEW_LIMIT else Status.OVER_LIMIT)

    midnight = start + timedelta(hours=1)
    second_day = Arrival("new-day", "new-day", midnight, 0.9)
    # A SQLite trigger forces the command transaction to fail after in-memory admission.
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("""
            CREATE TRIGGER temporary_failure BEFORE INSERT ON commands
            BEGIN SELECT RAISE(ABORT, 'simulated write failure'); END
        """)
        try:
            first_after_restart.offer(second_day)
        except sqlite3.IntegrityError:
            pass
        else:
            raise AssertionError("Ожидался отказ записи SQLite")
        db.execute("DROP TRIGGER temporary_failure")

    booked = first_after_restart.offer(second_day)
    assert booked.status == Status.ADMITTED and booked.places_before == REVIEW_LIMIT
    return dict(accepted_before_midnight=REVIEW_LIMIT, overflow_status=result.status,
                duplicate_claim_recovered=True, failed_write_retry_places_before=booked.places_before)


def main():
    with TemporaryDirectory() as folder:
        print(json.dumps({"stream": stream_scenarios(), "queue": queue_scenarios(Path(folder) / "queue.sqlite")},
                         ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
