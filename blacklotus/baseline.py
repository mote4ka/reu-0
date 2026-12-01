"""First BlackLotus baseline. Run with Python 3.10+ from a project checkout."""

import argparse
import csv
import math
import re
from bisect import bisect_left, bisect_right, insort_right
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from operator import itemgetter
from pathlib import Path
from tempfile import NamedTemporaryFile

from .paths import DATA_DIR, OUTPUTS_DIR


MSK = timezone(timedelta(hours=3), "MSK")
REVIEW_LIMIT = 40
EXPECTED_FRAUD_RATE = 0.025
CARD_CHANNELS = {"pos", "api"}
MISSING = {"", "-", "?", "??", "nan", "nat", "null", "n/a", "unknown", "deleted"}
CURRENCIES = {
    "rub": "RUB", "руб": "RUB", "руб.": "RUB", "rubb": "RUB", "₽": "RUB",
    "643": "RUB", "rur": "RUB", "usd": "USD", "$": "USD", "840": "USD",
    "eur": "EUR", "€": "EUR", "978": "EUR",
}
RUB_RATES = {"RUB": 1, "USD": 82, "EUR": 95}
TYPES = {
    "оплата": "payment", "pay": "payment", "payment": "payment",
    "перевод": "transfer", "p2p": "transfer", "transfer": "transfer",
    "вывод": "withdrawal", "снятие": "withdrawal", "cash_out": "withdrawal",
    "withdrawal": "withdrawal",
}
CITY_ALIASES = {
    "msk": "москва", "мск": "москва", "moscow": "москва", "moskva": "москва",
    "г. москва": "москва", "москваа": "москва", "спб": "санкт-петербург",
    "питер": "санкт-петербург", "с-петербург": "санкт-петербург",
    "st. petersburg": "санкт-петербург", "екб": "екатеринбург",
    "yekaterinburg": "екатеринбург", "нск": "новосибирск",
    "novosibirsk": "новосибирск", "новосибирк": "новосибирск",
    "н.новгород": "нижний новгород", "нижний": "нижний новгород",
    "nizhny novgorod": "нижний новгород", "казаньь": "казань", "самараа": "самара",
    "сочии": "сочи", "краснодарр": "краснодар", "калининградд": "калининград",
    "владивостокк": "владивосток", "алматыы": "алматы", "бишкекк": "бишкек",
    "дубайй": "дубай", "ереванн": "ереван", "стамбулл": "стамбул",
    "ташкентт": "ташкент",
}
CUSTOMER_ID = re.compile(r"(?:user_|u_?)?([0-9]{1,6})")
OTHER_PARTY_ID = re.compile(r"(?:m_[0-9]+|atm_[0-9]+|ext_[0-9a-f]+)")
RUBLE_SUFFIX = re.compile(r"\s*(?:руб\.?|₽)\s*$", re.IGNORECASE)
WINDOW_15M = timedelta(minutes=15)
WINDOW_60M = timedelta(hours=1)


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def text_key(value):
    stripped = value.strip().casefold()
    return "" if stripped in MISSING else stripped


def party_id(value):
    key = text_key(value)
    customer = CUSTOMER_ID.fullmatch(key)
    if customer:
        return f"u_{int(customer[1]):06d}"
    return key if OTHER_PARTY_ID.fullmatch(key) else ""


def number(value):
    token = "".join(RUBLE_SUFFIX.sub("", value).split()).replace(",", ".")
    try:
        parsed = float(token)
    except ValueError:
        return None
    return parsed if math.isfinite(parsed) else None


def currency_code(raw_currency, raw_amount):
    token = text_key(raw_currency)
    if not token and RUBLE_SUFFIX.search(raw_amount):
        return "RUB"
    return CURRENCIES.get(token)


def utc_iso(value):
    parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError(f"Expected an offset in {value!r}")
    return parsed.astimezone(timezone.utc)


def parse_event_time(value, received_at):
    value = value.strip().casefold()
    try:
        if value.isascii() and value.isdecimal() and len(value) in (10, 13):
            seconds = int(value) / (1000 if len(value) == 13 else 1)
            return datetime.fromtimestamp(seconds, timezone.utc)
        if value.startswith(("сегодня ", "вчера ")):
            word, time = value.split(maxsplit=1)
            day = received_at.astimezone(MSK).date() - timedelta(days=word == "вчера")
            parsed = datetime.combine(day, datetime.strptime(time, "%H:%M").time())
        elif re.match(r"[0-9]{2}\.[0-9]{2}\.[0-9]{4} ", value):
            parsed = datetime.strptime(value, "%d.%m.%Y %H:%M")
        else:
            parsed = datetime.fromisoformat(value.upper().replace("Z", "+00:00"))
    except (ValueError, OverflowError, OSError):
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=MSK)
    return parsed.astimezone(timezone.utc)


def moscow_day(instant):
    return instant.astimezone(MSK).date()


@dataclass(frozen=True, slots=True)
class Operation:
    record_id: str
    transaction_id: str
    received_at: datetime
    event_at: datetime
    sender: str
    receiver: str
    city: str
    channel: str
    amount_rub: float | None
    balance_share: float | None
    identity_fields: tuple
    event_time_status: str = "parsed"


def clean_operation(row, audit):
    received_at = utc_iso(row["ingestion_time"])
    event_at = parse_event_time(row["timestamp"], received_at)
    timestamp_ahead = event_at is not None and event_at > received_at
    status = "parsed"
    audit["timestamp_unparsed"] += event_at is None
    audit["timestamp_after_arrival"] += timestamp_ahead
    if event_at is None or timestamp_ahead:
        status = "future" if timestamp_ahead else "unparsed"
        event_at = received_at
    audit["arrival_lag_over_5m"] += received_at - event_at > timedelta(minutes=5)

    sender, receiver = party_id(row["sender_id"]), party_id(row["receiver_id"])
    city_key = text_key(row["geolocation"])
    city = CITY_ALIASES.get(city_key, city_key)
    channel = text_key(row["channel"])
    tx_type = TYPES.get(text_key(row["transaction_type"]), "")
    currency = currency_code(row["currency"], row["amount"])
    amount = number(row["amount"])
    amount_rub = amount * RUB_RATES[currency] if currency and amount is not None and amount > 0 else None
    balance = number(row["sender_balance_before"])
    balance_share = amount_rub / balance if amount_rub is not None and balance is not None and balance > 0 else None

    tx_id = text_key(row["transaction_id"])
    audit["transaction_id_missing"] += not tx_id
    audit["sender_unresolved"] += not sender
    audit["receiver_unresolved"] += not receiver
    audit["city_alias_normalized"] += city != city_key
    audit["currency_normalized"] += currency is not None and currency != row["currency"]
    audit["currency_unresolved"] += currency is None
    audit["amount_missing_or_nonpositive"] += amount is None or amount <= 0
    audit["balance_share_unavailable"] += balance_share is None

    identity_fields = (
        sender or text_key(row["sender_id"]), receiver or text_key(row["receiver_id"]),
        channel, tx_type, balance, text_key(row["device_id_sender"]),
        text_key(row["merchant_category"]),
    )
    return Operation(row["record_id"], tx_id, received_at, event_at, sender, receiver,
                     city, channel, amount_rub, balance_share, identity_fields, status)


def parse_vendor_row(row):
    tx_id = text_key(row["transaction_id"])
    score = number(row["vendor_score"])
    try:
        scored_at = utc_iso(row["scored_at"])
    except ValueError:
        scored_at = None
    status = "ok"
    if not tx_id:
        status = "missing_key"
    elif score is None or not 0 <= score <= 1:
        status = "invalid_score"
    elif scored_at is None:
        status = "invalid_time"
    return tx_id, score, scored_at, row["model_version"], status


def load_vendor(path):
    by_transaction = defaultdict(list)
    for row in read_rows(path):
        tx_id, score, scored_at, version, status = parse_vendor_row(row)
        if status == "ok":
            by_transaction[tx_id].append((scored_at, score, version))
    for entries in by_transaction.values():
        entries.sort()
    return by_transaction


@dataclass(frozen=True, slots=True)
class Features:
    sender_15m: int
    recipient_senders_60m: int
    balance_share: float | None
    city_switch_15m: bool
    vendor_score: float | None
    vendor_scored_at: datetime | None = None
    vendor_version: str | None = None


def score_rules(features, amount_rub):
    points = 3 if features.sender_15m >= 3 else int(features.sender_15m >= 2)
    points += 3 if features.recipient_senders_60m >= 4 else int(features.recipient_senders_60m >= 2)
    if features.balance_share is not None and amount_rub >= 1_000:
        points += 3 if features.balance_share >= 0.90 else int(features.balance_share >= 0.65)
    points += 2 * features.city_switch_15m
    if features.vendor_score is not None:
        points += 3 if features.vendor_score >= 0.85 else int(features.vendor_score >= 0.65)
    return points


@dataclass(frozen=True, slots=True)
class Decision:
    operation: Operation
    features: Features
    score: int


@dataclass(frozen=True, slots=True)
class ScoredRecord:
    record_id: str
    received_at: datetime
    decision: Decision


def history_window(history, event_at, duration):
    start = bisect_left(history, (event_at - duration, ""))
    end = bisect_left(history, (event_at, ""))
    return history[start:end]


class Replay:
    """Update history only after the decision for the current Kafka record."""

    def __init__(self, vendor):
        self.vendor = vendor
        self.by_transaction = defaultdict(dict)
        self.senders = defaultdict(list)
        self.recipients = defaultdict(list)
        self.record_ids = set()
        self.last_arrival = None

    def process(self, row, audit):
        return self.process_operation(clean_operation(row, audit), audit)

    def process_operation(self, op, audit):
        if not op.record_id or op.record_id in self.record_ids:
            raise ValueError(f"Missing or repeated record_id: {op.record_id!r}")
        if self.last_arrival is not None and op.received_at < self.last_arrival:
            raise ValueError("Expected train then test in ingestion_time order")
        self.record_ids.add(op.record_id)
        self.last_arrival = op.received_at

        identities = self.by_transaction[op.transaction_id] if op.transaction_id else {}
        previous = identities.get(op.identity_fields)
        if previous is not None:
            audit["duplicate_records"] += 1
            return ScoredRecord(op.record_id, op.received_at, previous)
        if identities:
            audit["transaction_id_collisions"] += 1

        vendor_score = vendor_scored_at = vendor_version = None
        if op.channel in CARD_CHANNELS:
            audit["canonical_card_operations"] += 1
            if not identities:
                entries = self.vendor.get(op.transaction_id, ())
                index = bisect_right(entries, op.received_at, key=itemgetter(0))
                if index:
                    vendor_scored_at, vendor_score, vendor_version = entries[index - 1]
                    audit["vendor_on_time"] += 1
                    audit[f"vendor_on_time_{vendor_version}"] += 1
                elif entries:
                    audit["vendor_later_only"] += 1

        prior_sends = history_window(self.senders.get(op.sender, ()), op.event_at, WINDOW_15M)
        prior_receipts = history_window(self.recipients.get(op.receiver, ()), op.event_at, WINDOW_60M)
        features = Features(
            len(prior_sends), len({sender for _, sender in prior_receipts}), op.balance_share,
            bool(op.city and any(city and city != op.city for _, city in prior_sends)), vendor_score,
            vendor_scored_at, vendor_version,
        )
        decision = Decision(op, features, score_rules(features, op.amount_rub))
        if op.transaction_id:
            identities[op.identity_fields] = decision
        if op.sender:
            insort_right(self.senders[op.sender], (op.event_at, op.city))
        if op.sender and op.receiver.startswith(("u_", "ext_")) and op.sender != op.receiver:
            insort_right(self.recipients[op.receiver], (op.event_at, op.sender))
        return ScoredRecord(op.record_id, op.received_at, decision)


def canonical_decisions(records):
    return [record.decision for record in records if record.record_id == record.decision.operation.record_id]


def link_complaints(path, train, train_end, *, follow_up=None, kinds=None):
    return link_complaint_rows(read_rows(path), train, train_end, follow_up=follow_up, kinds=kinds)


def link_complaint_rows(rows, train, train_end, *, follow_up=None, kinds=None, strict=False):
    matched, audit = match_complaint_rows(
        rows, train, train_end, follow_up=follow_up, kinds=kinds, strict=strict
    )
    return {op.record_id for op, _, _, _ in matched}, audit


def match_complaint_rows(rows, train, train_end, *, follow_up=None, kinds=None, strict=False):
    by_transaction = defaultdict(list)
    for decision in train:
        op = decision.operation
        if op.transaction_id:
            by_transaction[op.transaction_id].append(op)

    matches = []
    audit = Counter()
    for row in rows:
        if kinds is not None and row["complaint_type"] not in kinds:
            continue
        tx_id = text_key(row["transaction_id"])
        client = party_id(row["client_id"])
        try:
            created_at = datetime.fromisoformat(row["created_at_msk"])
            created_at = created_at.replace(tzinfo=MSK) if created_at.tzinfo is None else created_at.astimezone(MSK)
        except ValueError:
            audit["invalid_created_at"] += 1
            continue
        if created_at > train_end:
            audit["after_train_cutoff"] += 1
            continue
        if not tx_id:
            audit["missing_transaction_id"] += 1
            continue
        candidates = [op for op in by_transaction[tx_id]
                      if op.event_at <= created_at and (not client or not op.sender or client == op.sender)]
        if strict:
            if not client:
                audit["missing_client_id"] += 1
                continue
            candidates = [op for op in candidates if op.sender == client and op.received_at <= created_at]
        if strict or len(candidates) > 1:
            try:
                reported_day = datetime.strptime(row["operation_date"], "%d.%m.%Y").date()
            except ValueError:
                audit["invalid_operation_date"] += 1
                continue
            candidates = [op for op in candidates if moscow_day(op.event_at) == reported_day]
        if len(candidates) == 1:
            operation = candidates[0]
            if follow_up is not None and created_at > operation.received_at + follow_up:
                audit["after_follow_up"] += 1
                continue
            matches.append((operation, created_at, client, text_key(row.get("complaint_type", ""))))
            audit["linked_complaints"] += 1
        else:
            audit["unresolved_complaints"] += 1
            if len(candidates) > 1:
                audit["ambiguous_complaints"] += 1
    return matches, audit


def choose_threshold(calibration):
    days = {moscow_day(decision.operation.received_at) for decision in calibration}
    target = min(EXPECTED_FRAUD_RATE * len(calibration), REVIEW_LIMIT * len(days))
    histogram = Counter(decision.score for decision in calibration)
    count_above = 0
    best = max(histogram) + 1
    smallest_gap = target
    for score in sorted(histogram, reverse=True):
        if score == 0:
            break
        count_above += histogram[score]
        gap = abs(count_above - target)
        if gap < smallest_gap:
            best, smallest_gap = score, gap
    return best


def daily_reviews(decisions, threshold, *, limit=REVIEW_LIMIT, complained_ids=frozenset()):
    """Simulate accepting flagged operations in Kafka arrival order until the cap."""
    days = defaultdict(Counter)
    for decision in decisions:
        day = days[moscow_day(decision.operation.received_at)]
        day["operations"] += 1
        if decision.score >= threshold:
            day["candidates"] += 1
            if day["admitted"] < limit:
                day["admitted"] += 1
                if decision.operation.record_id in complained_ids:
                    day["admitted_with_complaint"] += 1
            else:
                day["overflow"] += 1
    return dict(days)


@dataclass(slots=True)
class Baseline:
    test_records: list[ScoredRecord]
    calibration: list[Decision]
    validation: list[Decision]
    test: list[Decision]
    validation_start: date
    threshold: int
    data_audit: dict[str, Counter]
    complaint_audit: Counter
    complained_records: set[str]
    reviews: dict[date, Counter]


def fit_baseline(data_dir):
    replay = Replay(load_vendor(data_dir / "vendor_scores.csv"))
    data_audit = {"train": Counter(), "test": Counter()}
    train_records = [replay.process(row, data_audit["train"]) for row in read_rows(data_dir / "train.csv")]
    test_records = [replay.process(row, data_audit["test"]) for row in read_rows(data_dir / "test.csv")]
    train = canonical_decisions(train_records)
    test = canonical_decisions(test_records)
    train_days = sorted({moscow_day(decision.operation.received_at) for decision in train})
    if len(train_days) < 2:
        raise ValueError("The training set needs at least two Moscow dates for temporal validation")
    if not test_records:
        raise ValueError("test.csv needs at least one record")
    validation_start = train_days[-max(1, len(train_days) // 5)]
    calibration = [decision for decision in train if moscow_day(decision.operation.received_at) < validation_start]
    validation = [decision for decision in train if moscow_day(decision.operation.received_at) >= validation_start]
    threshold = choose_threshold(calibration)
    complained, complaint_audit = link_complaints(data_dir / "complaints.csv", train, train_records[-1].received_at)
    return Baseline(test_records, calibration, validation, test, validation_start, threshold,
                    data_audit, complaint_audit, complained, daily_reviews(validation + test, threshold))


def write_submission(result, path):
    """Write a complete CSV before replacing any previous result."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=path.parent,
                                prefix=f".{path.name}.", delete=False) as stream:
            temp_path = Path(stream.name)
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(("record_id", "is_fraud"))
            writer.writerows((record.record_id, int(record.decision.score >= result.threshold))
                             for record in result.test_records)
        temp_path.replace(path)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def print_report(result):
    print("Порог:", result.threshold, "· начало временной проверки (МСК):", result.validation_start)
    for name, decisions in (("Калибровка", result.calibration), ("Валидация", result.validation), ("Тест", result.test)):
        flagged = sum(decision.score >= result.threshold for decision in decisions)
        print(f"{name}: {flagged:,} кандидатов из {len(decisions):,} уникальных операций")
    validation_complaints = [decision for decision in result.validation
                             if decision.operation.record_id in result.complained_records]
    matched_flags = sum(decision.score >= result.threshold for decision in validation_complaints)
    print(f"Валидация: {matched_flags} из {len(validation_complaints)} операций с жалобами помечены")
    print("Жалобы:", dict(result.complaint_audit))
    print("\nАудит", "train", "test", sep="\t")
    for name in sorted(result.data_audit["train"].keys() | result.data_audit["test"].keys()):
        print(name, result.data_audit["train"][name], result.data_audit["test"][name], sep="\t")
    print("\nДата МСК", "Уникальных операций", "Кандидатов", "На проверку", "Сверх лимита", sep="\t")
    for day, counts in result.reviews.items():
        print(day, counts["operations"], counts["candidates"], counts["admitted"], counts["overflow"], sep="\t")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output", type=Path, default=OUTPUTS_DIR / "submission_rules.csv")
    args = parser.parse_args()
    result = fit_baseline(args.data_dir)
    write_submission(result, args.output)
    print_report(result)
    print(f"\n{len(result.test_records):,} прогнозов записано в {args.output}")


if __name__ == "__main__":
    main()
