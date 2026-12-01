"""Compare causal receiver complaint signals with the main Poisson booster."""

import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
from datetime import timedelta
from operator import itemgetter
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from .baseline import canonical_decisions, match_complaint_rows, moscow_day
from .checkpoint2_analysis import simulate_queue
from .compare_models import FOLD_DAYS, FOLLOW_UP, complaints_at_budget, threshold_for_budget
from .etl_blacklotus import read_prepared
from .optimize_blacklotus import WEAK_VENDOR, known_training_feedback, weak_scores
from .paths import OUTPUTS_DIR
from .velocity import SenderVelocity


STRONG = {"не совершал операцию", "карта у меня, операцию не делал", "перевёл под давлением", "перевел под давлением"}
WINDOW = timedelta(days=7)
LIMIT = 40


def receiver_history(decisions, complaints):
    """Count distinct reporting clients for each receiver before the decision."""
    by_receiver = defaultdict(list)
    for operation, filed_at, client, kind in complaints:
        if operation.receiver.startswith(("u_", "ext_")) and client != operation.receiver:
            by_receiver[operation.receiver].append((filed_at, client, kind in STRONG))
    for reports in by_receiver.values():
        reports.sort()

    signals = []
    for decision in decisions:
        op = decision.operation
        if not op.receiver.startswith(("u_", "ext_")):
            signals.append((np.nan, np.nan))
            continue
        reports = by_receiver.get(op.receiver, ())
        start = bisect_left(reports, op.received_at - WINDOW, key=itemgetter(0))
        stop = bisect_left(reports, op.received_at, lo=start, key=itemgetter(0))
        visible = reports[start:stop]
        signals.append((len({client for _, client, _ in visible}),
                        len({client for _, client, strong in visible if strong})))
    return np.asarray(signals, dtype=float).reshape(-1, 2)


def compare(directory):
    records, matrices, complaints = read_prepared(directory)
    train = canonical_decisions(records["train"])
    train_end = records["train"][-1].received_at
    strict_links, audit = match_complaint_rows(complaints, train, train_end, strict=True)
    previous_links, _ = match_complaint_rows(complaints, train, train_end, follow_up=FOLLOW_UP)
    evaluation_ids = {op.record_id for op, _, _, _ in previous_links}
    by_kind = defaultdict(set)
    for op, _, _, kind in previous_links:
        by_kind[kind].add(op.record_id)
    print("Связка с проверкой клиента и даты", dict(audit))

    signal = receiver_history(train, strict_links)
    velocity = SenderVelocity()
    poisson = [velocity.observe(d.operation.sender, d.operation.event_at) for d in train]
    base = np.column_stack((matrices["train"][WEAK_VENDOR], poisson))
    expanded = np.column_stack((base, signal))
    days = np.asarray([moscow_day(d.operation.received_at).toordinal() for d in train])
    claimed = np.asarray([d.operation.record_id in evaluation_ids for d in train])
    first = moscow_day(train_end - FOLLOW_UP) - timedelta(days=3 * FOLD_DAYS)
    totals = defaultdict(Counter)
    print("Неделя\tВариант\tЖалобы в топ-40\tВ очереди\tПроверено\tЖалоб всего")
    with threadpool_limits(limits=1):
        for week in range(3):
            start = first + timedelta(days=week * FOLD_DAYS)
            boundaries = (start - timedelta(days=FOLD_DAYS), start, start + timedelta(days=FOLD_DAYS))
            fit, begin, end = np.searchsorted(days, [day.toordinal() for day in boundaries])
            if not 0 < fit < begin < end:
                raise ValueError("Недостаточно операций для временной проверки")
            original = known_training_feedback(train, complaints, fit)
            strict = known_training_feedback(train, complaints, fit, strict=True)
            print(f"# {start} · жалоб при обучении: {original[1].sum()} / {strict[1].sum()} · "
                  f"операций с известной жалобой на получателя: {(signal[begin:end, 0] > 0).sum()}", flush=True)
            for name, matrix, (mature, labels) in (
                ("Основной бустинг", base, original),
                ("Строгая связка", base, strict),
                ("Строгая связка + история", expanded, strict),
            ):
                reference, scores = weak_scores(matrix[:mature], labels, matrix[fit:begin], matrix[begin:end])
                threshold = threshold_for_budget(reference, len(set(days[fit:begin])), limit=LIMIT)
                queue = sum(simulate_queue(train[begin:end], scores, threshold, LIMIT, evaluation_ids).values(), Counter())
                top, _ = complaints_at_budget(scores, days[begin:end], claimed[begin:end], LIMIT)
                counts = Counter(top=int(top), found=queue["admitted_with_complaint"], reviews=queue["admitted"],
                                 known=int(claimed[begin:end].sum()))
                totals[name].update(counts)
                print(start, name, *counts.values(), sep="\t", flush=True)
                for kind, ids in sorted(by_kind.items()):
                    found = sum(simulate_queue(train[begin:end], scores, threshold, LIMIT, ids).values(), Counter())
                    eligible = sum(d.operation.record_id in ids for d in train[begin:end])
                    totals[name][kind] += found["admitted_with_complaint"]
                    totals[name]["eligible " + kind] += eligible

    for name, total in totals.items():
        print("Все недели", name, *(total[key] for key in ("top", "found", "reviews", "known")), sep="\t")
        for kind in sorted(by_kind):
            print("Тип жалобы", name, kind, total[kind], total["eligible " + kind], sep="\t")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--etl-dir", type=Path, default=OUTPUTS_DIR / "etl")
    compare(parser.parse_args().etl_dir)
