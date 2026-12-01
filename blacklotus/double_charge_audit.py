"""Check complaint linkage, distinct payment pairs and Kafka redeliveries in train."""

import argparse
import csv
import json
from bisect import bisect_left
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

from .baseline import Operation, Replay, canonical_decisions, currency_code, link_complaint_rows, moscow_day, number, party_id, read_rows
from .compare_models import FOLLOW_UP
from .paths import DATA_DIR, OUTPUTS_DIR


DAY = timedelta(days=1)
HOUR = timedelta(hours=1)
RULES = ("exact_1h", "payee_1pct_24h", "payee_1pct_24h_two_ids", "payee_5pct_72h", "sender_1pct_24h",
         "sender_5pct_72h", "same_payee_any_amount_72h")


@dataclass(frozen=True)
class Payment:
    op: Operation
    currency: str | None
    amount: float | None


def audit_pairs(payments):
    """Track both endpoints offline; online flags only use previously arrived rows."""
    senders = defaultdict(list)
    for i, payment in enumerate(payments):
        if payment.op.sender:
            senders[payment.op.sender].append(i)
    online = {name: set() for name in RULES}
    either = {name: set() for name in RULES}
    for indices in senders.values():
        indices.sort(key=lambda i: (payments[i].op.event_at, i))
        times = [payments[i].op.event_at for i in indices]
        for pos, index in enumerate(indices):
            current = payments[index]
            op = current.op
            start = bisect_left(times, op.event_at - 3 * DAY, hi=pos)
            for other in indices[start:pos]:
                past = payments[other]
                if op.transaction_id and op.transaction_id == past.op.transaction_id:
                    continue
                gap = op.event_at - past.op.event_at
                payee = bool(op.receiver and op.receiver == past.op.receiver)
                same_type = bool(op.identity_fields[3] and op.identity_fields[3] == past.op.identity_fields[3])
                ratio = float("inf")
                if (current.currency and current.currency == past.currency and current.amount
                        and past.amount and min(current.amount, past.amount) > 0):
                    ratio = abs(current.amount - past.amount) / past.amount
                strict = payee and same_type and gap <= DAY and ratio <= .01
                matches = (payee and same_type and gap <= HOUR and ratio == 0, strict,
                           strict and bool(op.transaction_id and past.op.transaction_id),
                           payee and ratio <= .05, gap <= DAY and ratio <= .01, ratio <= .05, payee)
                for name, match in zip(RULES, matches, strict=True):
                    if match:
                        either[name].update((other, index))
                        if other < index:
                            online[name].add(index)
    return online, either


def tentative_by_amount(row, payments):
    """Sensitivity check for missing transaction IDs; never included in the labels."""
    try:
        day = datetime.strptime(row["operation_date"], "%d.%m.%Y").date()
    except ValueError:
        return []
    sender, amount = party_id(row["client_id"]), number(row["amount_claimed"])
    if not sender or amount is None or amount <= 0:
        return []
    return [p.op.record_id for p in payments if p.op.sender == sender and moscow_day(p.op.event_at) == day
            and any(v and abs(amount-v) <= .01 * v for v in (p.amount, p.op.amount_rub))]


def run(data_dir, output):
    kafka, counters = Replay({}), Counter()
    records, payments = [], []
    redelivered = Counter()
    for row in read_rows(data_dir / "train.csv"):
        rec = kafka.process(row, counters)
        records.append(rec)
        op = rec.decision.operation
        if op.record_id == rec.record_id:
            payments.append(Payment(op, currency_code(row["currency"], row["amount"]), number(row["amount"])))
        else:
            redelivered[op.record_id] += 1
    canonical = canonical_decisions(records)
    id_index = {p.op.record_id: i for i, p in enumerate(payments)}
    assert [d.operation.record_id for d in canonical] == list(id_index)
    first, cutoff = records[0].received_at, records[-1].received_at
    complaints = [r for r in read_rows(data_dir / "complaints.csv") if r["complaint_type"] == "двойное списание"]
    linked, linkage = link_complaint_rows(complaints, canonical, cutoff)
    mature, horizon_audit = link_complaint_rows(complaints, canonical, cutoff, follow_up=FOLLOW_UP)
    targets = {id_index[k] for k in linked}
    online, either = audit_pairs(payments)
    retries = {id_index[k] for k in redelivered}
    totals = []
    for name in RULES:
        totals.append(dict(rule=name, online_flags=len(online[name]), online_with_complaint=len(online[name] & targets),
                           offline_either=len(either[name]), offline_with_complaint=len(either[name] & targets)))
    output.mkdir(parents=True, exist_ok=True)
    with (output / "rules.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, totals[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(totals)
    cases = []
    for row in complaints:
        keys, match_info = link_complaint_rows([row], canonical, cutoff)
        key = next(iter(keys), "")
        index = id_index.get(key)
        op = payments[index] if key else None
        fields = bool(op and op.op.sender and op.op.receiver and op.op.identity_fields[3]
                      and op.currency and op.amount is not None and op.amount > 0)
        tentative = tentative_by_amount(row, payments) if not key else []
        claimed = number(row["amount_claimed"])
        ratio = (claimed / op.amount if op and op.currency == "RUB" and op.amount and op.amount > 0
                 and claimed is not None and claimed > 0 else None)
        cases.append(dict(complaint_id=row["complaint_id"], record_id=key, linkage=next(iter(match_info)),
                          in_72h=int(key in mature), strict_fields=int(fields), kafka_extra_rows=redelivered[key],
                          full_72h_on_both_sides=int(bool(op and first+3*DAY <= op.op.event_at <= cutoff-3*DAY)),
                          claimed_over_rub_amount=ratio, tentative_for_missing_id=" ".join(tentative),
                          tentative_with_strict_pair=sum(id_index[k] in either["payee_1pct_24h"] for k in tentative),
                          **{k: int(index in either[k]) for k in RULES}))
    with (output / "cases.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, cases[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(cases)
    result = dict(rows=len(records), canonical=len(payments), complaints=len(complaints),
                  linked_unique=len(targets), linked_72h=len(mature), linkage=linkage, horizon_audit=horizon_audit,
                  extra_rows=sum(redelivered.values()), originals_redelivered=len(retries),
                  linked_redelivered=len(targets & retries), strict_fields=sum(r["strict_fields"] for r in cases),
                  full_72h=sum(r["full_72h_on_both_sides"] for r in cases))
    (output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUTS_DIR / "double-charge")
    args = parser.parse_args()
    run(args.data_dir, args.output_dir)
