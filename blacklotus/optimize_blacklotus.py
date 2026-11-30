"""Compare a weak-label fraud ranker with the current BlackLotus ensemble."""

import argparse
from bisect import bisect_left, insort_right
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, time, timedelta
from ipaddress import ip_address
from operator import attrgetter, itemgetter
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import OneHotEncoder
from threadpoolctl import threadpool_limits

from .baseline import (
    Replay, canonical_decisions, history_window, link_complaint_rows, link_complaints, load_vendor, moscow_day,
    number, read_rows, text_key,
)
from .checkpoint2_analysis import ensemble_scores, observe_sender, simulate_queue
from .compare_models import (
    FOLD_DAYS, FOLLOW_UP, autoencoder_anomalies, autoencoder_context, complaints_at_budget,
    rarity, shared_autoencoder_features, threshold_for_budget,
)
from .isolation_forest import isolation_anomalies, operation_features, write_predictions
from .paths import DATA_DIR


BASELINE = "Ансамбль 80/20"
FOREST = "Isolation Forest"
WEAK_SIMPLE = "Бустинг по жалобам · 6 признаков"
WEAK_HISTORY = "Бустинг по жалобам · история"
WEAK_VENDOR = "Бустинг по жалобам · история + вендор"
BLEND = "70% бустинг + 30% Isolation Forest"
CANDIDATES = (WEAK_SIMPLE, WEAK_HISTORY, WEAK_VENDOR, BLEND)
WINDOW_5M = timedelta(minutes=5)
WINDOW_60M = timedelta(hours=1)
CHANNELS = ("mobile_app", "web", "atm", "pos", "api")
MODEL_FEATURE_COLUMNS = (
    "amount_rub", "sender_operations_5m", "sender_operations_60m", "balance_share",
    "receiver_inactive_days", "receiver_senders_60m", "sender_age_days", "receiver_age_days",
    "amount_to_median_30d", "known_device_30d", "sender_operations_15m", "city_switch_15m",
    "sender_recipients_60m", "same_receiver_operations_60m", "new_device_60m", "new_ip_60m",
    "device_senders_60m", "ip_senders_60m", "receiver_senders_5m",
    *(f"channel_{name}" for name in CHANNELS),
)
EXPLICIT_DENIAL = {"не совершал операцию", "карта у меня, операцию не делал"}


@dataclass(frozen=True, slots=True)
class RecentPayment:
    event_at: datetime
    receiver: str
    device: str
    ip: str


by_event_time = attrgetter("event_at")


def known_ip(raw):
    try:
        ip = ip_address(raw.strip())
    except ValueError:
        return ""
    return "" if ip.is_unspecified or ip.is_loopback else str(ip)


def age_days(value):
    parsed = number(value)
    return parsed if parsed is not None and parsed >= 0 else None


def prior_entries(history, event_time, window):
    end = bisect_left(history, event_time, key=by_event_time)
    start = bisect_left(history, event_time - window, hi=end, key=by_event_time)
    return history[start:end]


class ExtendedHistory:
    def __init__(self):
        self.sender_amount = defaultdict(list)
        self.sender_payments = defaultdict(list)
        self.device_users = defaultdict(list)
        self.ip_users = defaultdict(list)

    def observe(self, row, replay, decision):
        op = decision.operation
        device = text_key(row["device_id_sender"])
        ip = known_ip(row["ip_address_sender"])
        ratio, device_seen = observe_sender(op, device, self.sender_amount)
        recent = prior_entries(self.sender_payments.get(op.sender, ()), op.event_at, WINDOW_60M)
        recipients = {p.receiver for p in recent if p.receiver}
        known_devices = {p.device for p in recent if p.device}
        known_ips = {p.ip for p in recent if p.ip}
        earlier_receipts = history_window(replay.recipients.get(op.receiver, ()), op.event_at, WINDOW_5M)
        by_device = history_window(self.device_users.get(device, ()), op.event_at, WINDOW_60M)
        by_ip = history_window(self.ip_users.get(ip, ()), op.event_at, WINDOW_60M)
        same_receiver = sum(p.receiver == op.receiver for p in recent) if op.receiver and op.sender else None
        share_device = len({sender for _, sender in by_device}) if device else None
        share_ip = len({sender for _, sender in by_ip}) if ip else None

        if op.sender:
            insort_right(self.sender_payments[op.sender], RecentPayment(op.event_at, op.receiver, device, ip), key=by_event_time)
            if device:
                insort_right(self.device_users[device], (op.event_at, op.sender))
            if ip:
                insort_right(self.ip_users[ip], (op.event_at, op.sender))

        return (
            age_days(row["sender_account_age_days"]), age_days(row["receiver_account_age_days"]),
            ratio, device_seen, decision.features.sender_15m if op.sender else None,
            int(decision.features.city_switch_15m) if op.city else None,
            len(recipients) if op.sender else None, same_receiver,
            int(device not in known_devices) if device and known_devices else None,
            int(ip not in known_ips) if ip and known_ips else None,
            share_device, share_ip,
            len({sender for _, sender in earlier_receipts}) if op.receiver else None,
            *(int(op.channel == channel) for channel in CHANNELS),
        )


def read_features(path, replay, history):
    records, forest_rows, ae_rows, rich_rows, vendor = [], [], [], [], []
    audit = Counter()
    for row in read_rows(path):
        record = replay.process(row, audit)
        records.append(record)
        decision = record.decision
        if record.record_id != decision.operation.record_id:
            continue
        forest = operation_features(row, replay, decision)
        context = autoencoder_context(row, decision.operation)
        forest_rows.append(forest)
        ae_rows.append(shared_autoencoder_features(row, decision.operation, forest, context))
        rich_rows.append(forest + history.observe(row, replay, decision))
        vendor.append(decision.features.vendor_score)

    matrix = {
        FOREST: np.asarray(forest_rows, dtype=float),
        BASELINE: np.asarray(ae_rows, dtype=float),
        WEAK_HISTORY: np.asarray(rich_rows, dtype=float),
    }
    matrix[WEAK_VENDOR] = np.column_stack((matrix[WEAK_HISTORY], np.asarray(vendor, dtype=float)))
    matrix[WEAK_SIMPLE] = matrix[FOREST]
    for feature_array in matrix.values():
        feature_array[~np.isfinite(feature_array)] = np.nan
    return records, matrix


def weak_scores(train, labels, calibration, evaluation):
    positive = np.count_nonzero(labels)
    negative = len(labels) - positive
    if not positive or not negative:
        raise ValueError("Для прогона нужны операции с жалобами и операции без подтверждённой обратной связи")
    weights = np.where(labels, np.sqrt(negative / positive), 1.0)
    model = HistGradientBoostingClassifier(max_iter=120, max_leaf_nodes=9, learning_rate=0.06,
                                           min_samples_leaf=30, l2_regularization=1.5,
                                           early_stopping=False, random_state=42)
    model.fit(train, labels, sample_weight=weights)
    return model.predict_proba(calibration)[:, 1], model.predict_proba(evaluation)[:, 1]


def known_training_feedback(train, complaints_file, fit_end):
    cutoff = train[fit_end].operation.received_at
    matured_end = bisect_left(train, cutoff - FOLLOW_UP, hi=fit_end, key=lambda d: d.operation.received_at)
    matured = train[:matured_end]
    rows = read_rows(complaints_file) if isinstance(complaints_file, Path) else complaints_file
    linked, _ = link_complaint_rows(rows, matured, cutoff, follow_up=FOLLOW_UP)
    labels = np.array([d.operation.record_id in linked for d in matured])
    return matured_end, labels


def fit_methods(train, matrices, complaints_file, fit_end, calibration, evaluation):
    matured_end, labels = known_training_feedback(train, complaints_file, fit_end)
    forest = isolation_anomalies(matrices[FOREST][:fit_end], matrices[FOREST][calibration], evaluation[FOREST])
    autoencoder = autoencoder_anomalies(matrices[BASELINE][:fit_end], matrices[BASELINE][calibration], evaluation[BASELINE])
    ensemble_calibration, ensemble_evaluation, _ = ensemble_scores(forest, autoencoder)
    distributions = {BASELINE: (ensemble_calibration, ensemble_evaluation), FOREST: forest}
    for name in (WEAK_SIMPLE, WEAK_HISTORY, WEAK_VENDOR):
        x = matrices[name]
        distributions[name] = weak_scores(x[:matured_end], labels, x[calibration], evaluation[name])
    weak_reference, weak_evaluation = distributions[WEAK_VENDOR]
    forest_reference, forest_evaluation = forest
    distributions[BLEND] = (
        0.7 * rarity(weak_reference, weak_reference) + 0.3 * rarity(forest_reference, forest_reference),
        0.7 * rarity(weak_reference, weak_evaluation) + 0.3 * rarity(forest_reference, forest_evaluation),
    )
    return distributions, int(np.count_nonzero(labels))


def validate(train, matrices, complaints_file, train_end):
    dates = np.array([moscow_day(d.operation.received_at).toordinal() for d in train])
    labels, _ = link_complaints(complaints_file, train, train_end, follow_up=FOLLOW_UP)
    claimed = np.array([d.operation.record_id in labels for d in train])
    explicit, _ = link_complaints(complaints_file, train, train_end, follow_up=FOLLOW_UP, kinds=EXPLICIT_DENIAL)
    denied = np.array([d.operation.record_id in explicit for d in train])
    first_date = moscow_day(train_end - FOLLOW_UP) - timedelta(days=3 * FOLD_DAYS)
    totals = defaultdict(Counter)
    recent = {}
    print("Период\tЛимит\tМетод\tЖалобы в top-k\tПроверок\tЖалобы в очереди\tЖалоб в периоде")
    for i in range(3):
        start = first_date + timedelta(days=i * FOLD_DAYS)
        cuts = [d.toordinal() for d in (start - timedelta(days=FOLD_DAYS), start, start + timedelta(days=FOLD_DAYS))]
        fit_end, calibration_end, validation_end = np.searchsorted(dates, cuts)
        if not 0 < fit_end < calibration_end < validation_end:
            raise ValueError("Недостаточно данных до и после калибровки")
        calibration, evaluation = slice(fit_end, calibration_end), slice(calibration_end, validation_end)
        validation = {name: x[evaluation] for name, x in matrices.items()}
        distributions, positives = fit_methods(train, matrices, complaints_file, fit_end, calibration, validation)
        print(f"# {start}, жалоб доступно при обучении: {positives}")
        days = len(set(dates[calibration]))
        complaint_count = int(np.count_nonzero(claimed[evaluation]))
        denied_count = int(np.count_nonzero(denied[evaluation]))
        for limit in (40, 20):
            for name, (reference, scores) in distributions.items():
                threshold = threshold_for_budget(reference, days, limit=limit)
                queues = simulate_queue(train[evaluation], scores, threshold, limit, labels)
                counts = sum(queues.values(), Counter())
                top, _ = complaints_at_budget(scores, dates[evaluation], claimed[evaluation], limit)
                explicit_queue = simulate_queue(train[evaluation], scores, threshold, limit, explicit)
                denial_hits = sum(day["admitted_with_complaint"] for day in explicit_queue.values())
                counts.update(top=int(top), complaints=complaint_count, dev_top=int(top) if i < 2 else 0,
                              denial_hits=denial_hits, denials=denied_count)
                totals[(limit, name)].update(counts)
                if i == 2:
                    recent[(limit, name)] = counts
                print(start, limit, name, top, counts["admitted"], counts["admitted_with_complaint"], complaint_count, sep="\t", flush=True)

    print("\nВсего\tЛимит\tМетод\tЖалобы в top-k\tПроверок\tЖалобы в очереди\tЖалоб всего\tОтрицаний в очереди\tОтрицаний всего")
    for (limit, name), counts in totals.items():
        print("Все недели", limit, name, counts["top"], counts["admitted"], counts["admitted_with_complaint"],
              counts["complaints"], counts["denial_hits"], counts["denials"], sep="\t")
    winner = max(CANDIDATES, key=lambda name: totals[(40, name)]["dev_top"])
    print(f"Кандидат выбран по двум первым отрезкам: {winner}. Контрольный top-40: "
          f"{recent[(40, winner)]['top']} против {recent[(40, BASELINE)]['top']} у ансамбля.")
    return winner, recent[(40, winner)]["top"] > recent[(40, BASELINE)]["top"]


def fit_category_encoder(training_categories):
    return OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(training_categories)


def predict_candidate(path, name, train, train_matrix, test_records, test_matrix, complaints_file, *, categories=None):
    if not train or not test_records:
        raise ValueError("Для выгрузки нужны непустые train.csv и test.csv")
    test = canonical_decisions(test_records)
    training_dates = [moscow_day(d.operation.received_at) for d in train]
    fit_end = bisect_left(training_dates, training_dates[-1] - timedelta(days=FOLD_DAYS - 1))
    if not 0 < fit_end < len(train):
        raise ValueError("Нужны отдельные периоды обучения и калибровки")
    calibration = slice(fit_end, None)
    train_index = {d.operation.record_id: i for i, d in enumerate(train)}
    inherited = sorted({train_index[r.decision.operation.record_id] for r in test_records
                        if r.decision.operation.record_id in train_index})
    targets = test + [train[i] for i in inherited]

    def prediction_matrix(key):
        replayed = train_matrix[key][inherited]
        return np.vstack((test_matrix[key], replayed)) if test else replayed

    learner = WEAK_VENDOR if name == BLEND else name
    matrix = train_matrix[learner]
    mature, labels = known_training_feedback(train, complaints_file, fit_end)
    fit, calibrate, predict = matrix[:mature], matrix[calibration], prediction_matrix(learner)
    if categories is not None:
        train_categories, test_categories = categories
        encoder = fit_category_encoder(train_categories[:mature])
        target_categories = np.vstack((test_categories, train_categories[inherited]))
        fit = np.column_stack((fit, encoder.transform(train_categories[:mature])))
        calibrate = np.column_stack((calibrate, encoder.transform(train_categories[calibration])))
        predict = np.column_stack((predict, encoder.transform(target_categories)))
    reference, score = weak_scores(fit, labels, calibrate, predict)
    if name == BLEND:
        forest = train_matrix[FOREST]
        forest_reference, forest_score = isolation_anomalies(forest[:fit_end], forest[calibration], prediction_matrix(FOREST))
        score = 0.7 * rarity(reference, score) + 0.3 * rarity(forest_reference, forest_score)
        reference = 0.7 * rarity(reference, reference) + 0.3 * rarity(forest_reference, forest_reference)
    threshold = threshold_for_budget(reference, len(set(training_dates[calibration])))
    selected = {d.operation.record_id for d, s in zip(targets, score, strict=True) if s >= threshold}
    write_predictions(path, test_records, selected)
    counts = sum(simulate_queue(test, score[:len(test)], threshold, 40).values(), Counter())
    labels = sum(r.decision.operation.record_id in selected for r in test_records)
    if categories is not None:
        print(f"Категория продавца и тип операции · порог {threshold:.10f}")
    print(f"Кандидат {path.name} · {len(test_records):,} строк · {labels:,} меток 1 · "
          f"{counts['candidates']:,} уникальных кандидатов · {counts['admitted']:,} в очередь · {counts['overflow']:,} сверх лимита")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--candidate", type=Path, help="Сохранить отдельный CSV, если контрольный top-40 улучшился")
    args = parser.parse_args()
    if args.candidate is not None and (args.candidate.exists() or args.candidate.name == "submission.csv"):
        parser.error("Для эксперимента нужен новый путь к CSV с отдельным именем")
    replay = Replay(load_vendor(args.data_dir / "vendor_scores.csv"))
    history = ExtendedHistory()
    train_records, matrices = read_features(args.data_dir / "train.csv", replay, history)
    train = canonical_decisions(train_records)
    complaints_file = args.data_dir / "complaints.csv"
    with threadpool_limits(limits=1):
        winner, improved = validate(train, matrices, complaints_file, replay.last_arrival)
        if args.candidate is not None and improved:
            test_records, test = read_features(args.data_dir / "test.csv", replay, history)
            predict_candidate(args.candidate, winner, train, matrices, test_records, test, complaints_file)


if __name__ == "__main__":
    main()
