"""SQLite-backed review queue for a single shared database file."""

import json
import sqlite3
from contextlib import closing
from datetime import datetime
from threading import Lock

from .baseline import REVIEW_LIMIT
from .review_queue import AnalystQueue, Arrival


class PersistentAnalystQueue:
    """Restore bookings and claims from a durable command log.

    Queue instances sharing the same file serialize their operations in SQLite.
    A successful claim can be retried with the same request ID after a restart.
    """

    def __init__(self, path, policy, limit=REVIEW_LIMIT):
        self.path = path
        self.policy = policy
        self.limit = limit
        self._lock = Lock()
        self._reset()
        config = json.dumps({
            "limit": limit, "normal": policy.normal, "strict": policy.strict,
            "forecast": [[instant.isoformat() for instant in day] for day in policy.forecast.daily_times],
        }, sort_keys=True)
        with closing(sqlite3.connect(path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("CREATE TABLE IF NOT EXISTS config (id INTEGER PRIMARY KEY, value TEXT NOT NULL)")
            db.execute("""
                CREATE TABLE IF NOT EXISTS commands (
                    seq INTEGER PRIMARY KEY, action TEXT NOT NULL, key TEXT NOT NULL, payload TEXT NOT NULL,
                    UNIQUE(action, key)
                )
            """)
            db.execute("INSERT OR IGNORE INTO config VALUES (1, ?)", (config,))
            if db.execute("SELECT value FROM config WHERE id = 1").fetchone()[0] != config:
                raise ValueError("Параметры очереди отличаются от сохранённых")

    def _reset(self):
        self._queue = AnalystQueue(self.policy, self.limit)
        self._last_seq = 0
        self._results = {}

    def _apply(self, action, key, payload):
        values = json.loads(payload)
        instant = datetime.fromisoformat(values["at"])
        if action == "offer":
            return self._queue.offer(Arrival(key, values["canonical_id"], instant, values["score"]))
        return self._queue.take_next(instant)

    def _execute(self, action, key, values):
        if not key:
            raise ValueError("Для повтора запроса нужен непустой идентификатор")
        payload = json.dumps(values, sort_keys=True)
        with self._lock:
            try:
                with closing(sqlite3.connect(self.path)) as db, db:
                    db.execute("BEGIN IMMEDIATE")
                    for seq, previous, ident, saved in db.execute(
                        "SELECT seq, action, key, payload FROM commands WHERE seq > ? ORDER BY seq", (self._last_seq,)
                    ):
                        self._results[previous, ident] = (saved, self._apply(previous, ident, saved))
                        self._last_seq = seq
                    cached = self._results.get((action, key))
                    if cached is not None:
                        if cached[0] != payload:
                            raise ValueError("Повтор запроса содержит другие данные")
                        return cached[1]
                    result = self._apply(action, key, payload)
                    cursor = db.execute("INSERT INTO commands(action, key, payload) VALUES (?, ?, ?)",
                                        (action, key, payload))
                    self._last_seq = cursor.lastrowid
                    self._results[action, key] = (payload, result)
                    return result
            except Exception:
                self._reset()
                raise

    def offer(self, arrival):
        return self._execute("offer", arrival.record_id, dict(
            at=arrival.received_at.isoformat(), canonical_id=arrival.canonical_id, score=arrival.score,
        ))

    def take_next(self, now, *, request_id):
        return self._execute("take", request_id, dict(at=now.isoformat()))
