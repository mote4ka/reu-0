"""Serve the submission ensemble locally and monitor recent unique operations."""

import argparse
import csv
import json
from collections import Counter, deque
from datetime import timedelta
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
from threadpoolctl import threadpool_limits

from baseline import Replay, canonical_decisions, moscow_day
from compare_models import (
    ENSEMBLE_WEIGHTS, FOLD_DAYS, FOREST, SHARED_AUTOENCODER, autoencoder_context,
    collect_model_data, fit_autoencoder_scorer, rarity, shared_autoencoder_features, threshold_for_budget,
)
from isolation_forest import fit_isolation_scorer, operation_features
from .paths import DATA_DIR

FEATURES = ("Сумма в рублях", "Платежи за 5 минут", "Платежи за час", "Доля баланса",
            "Дни без активности получателя", "Отправители получателю за час")
# Replace corresponding inputs in both models together, including missing-value flags.
GROUPS = (
    ("Сумма, валюта и баланс", (0, 3), (0, 1, 2, 8, 9, 13)),
    ("Частота операций отправителя", (1, 2), (14, 15)),
    ("Активность получателя", (4, 5), (5, 12, 16)),
    ("Возраст счетов", (), (3, 4, 10, 11)),
    ("Час поступления", (), (6, 7)),
)


def drift(reference, current):
    if len(current) < 100:
        return {"status": "insufficient_data", "count": len(current), "action": "Накопить 100 уникальных операций."}
    alerts = []
    for name, base, recent in zip(FEATURES, reference.T, np.asarray(current).T, strict=True):
        finite = base[np.isfinite(base)]
        edges = np.unique(np.quantile(finite, np.linspace(0, 1, 11))) if len(finite) else []
        def distribution(values):
            valid = values[np.isfinite(values)]
            counts = np.bincount(np.searchsorted(edges, valid, side="left"), minlength=len(edges) + 1)
            return np.append(counts, len(values) - len(valid)) / len(values)
        distance = float(np.abs(distribution(base) - distribution(recent)).sum() / 2)
        if distance >= 0.20:
            alerts.append({"feature": name, "distance": round(distance, 4)})
    return {"status": "drift" if alerts else "ok", "count": len(current), "alerts": alerts,
            "action": ("Проверить пропуски, валюту и состав потока по каналам. При устойчивом сдвиге "
                       "сравнить качество на свежей неделе с поступившими жалобами перед переобучением."
                       if alerts else "Продолжать мониторинг.")}


class Inference:
    def __init__(self, data_dir):
        path = data_dir / "train.csv"
        with path.open(encoding="utf-8-sig") as stream:
            self.fields = tuple(next(csv.reader(stream)))
        self.replay = Replay({})
        records, matrices = collect_model_data(path, self.replay)
        originals = canonical_decisions(records)
        days = [moscow_day(d.operation.received_at) for d in originals]
        start = days[-1] - timedelta(days=FOLD_DAYS - 1)
        cut = sum(day < start for day in days)
        self.scorers = {}
        self.ref = {}
        self.typical = {}
        self.history = {}
        names = (FOREST, SHARED_AUTOENCODER)
        for name, fit in zip(names, (fit_isolation_scorer, fit_autoencoder_scorer), strict=True):
            x = matrices[name]
            self.scorers[name] = fit(x[:cut])
            self.ref[name] = self.scorers[name](x[cut:])
            self.typical[name] = np.nanmedian(x[cut:], axis=0)
        self.reference = matrices[FOREST][cut:]
        calibration = sum(ENSEMBLE_WEIGHTS[n] * rarity(self.ref[n], self.ref[n]) for n in names)
        self.threshold = float(threshold_for_budget(calibration, len(set(days[cut:]))))
        for i, d in enumerate(originals):
            self.history[d.operation.record_id] = tuple(matrices[n][i] for n in names)
        self.recent = deque(maxlen=500)

    def predict(self, row):
        if not isinstance(row, dict):
            raise ValueError("Ожидается JSON-объект одной транзакции")
        fields = set(self.fields) - row.keys()
        if fields:
            raise ValueError("Отсутствуют поля: " + ", ".join(sorted(fields)))
        if any(not isinstance(row[k], (str, int, float)) for k in self.fields):
            raise ValueError("Передайте скалярные значения. Пропуски обозначаются пустой строкой")
        row = {k: str(row[k]) for k in self.fields}
        record = self.replay.process(row, Counter())
        d = record.decision
        key = d.operation.record_id
        duplicate = record.record_id != key
        if not duplicate:
            forest = operation_features(row, self.replay, d)
            auto = shared_autoencoder_features(row, d.operation, forest, autoencoder_context(row, d.operation))
            self.history[key] = tuple(np.asarray(v, dtype=float) for v in (forest, auto))
            self.recent.append(self.history[key][0])
        scores = np.zeros(1 + len(GROUPS))
        parts = {}
        for j, name in enumerate((FOREST, SHARED_AUTOENCODER)):
            vectors = np.tile(self.history[key][j], (len(scores), 1))
            for i, group in enumerate(GROUPS, 1):
                columns = list(group[j + 1])
                vectors[i, columns] = self.typical[name][columns]
            values = ENSEMBLE_WEIGHTS[name] * rarity(self.ref[name], self.scorers[name](vectors))
            parts[name] = float(values[0])
            scores += values
        reasons = sorted(({"group": g[0], "score_drop_if_typical": float(scores[0] - s)}
                          for g, s in zip(GROUPS, scores[1:], strict=True) if s < scores[0]),
                         key=lambda r: -r["score_drop_if_typical"])
        return dict(record_id=record.record_id, canonical_id=key, duplicate=duplicate,
                    is_fraud=int(scores[0] >= self.threshold), score=float(scores[0]), threshold=self.threshold,
                    weighted_model_scores=parts, reasons=reasons)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    service = Inference(DATA_DIR)

    class Handler(BaseHTTPRequestHandler):
        def respond(self, code, data):
            body = json.dumps(data, ensure_ascii=False, allow_nan=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            if self.path != "/predict":
                return self.respond(404, {"error": "Unknown route"})
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 65536:
                    raise ValueError("Размер запроса должен быть от 1 до 65536 байт")
                result = service.predict(json.loads(self.rfile.read(size)))
            except (ValueError, OverflowError) as error:
                return self.respond(400, {"error": str(error)})
            self.respond(200, result)

        def do_GET(self):
            if self.path == "/drift":
                return self.respond(200, drift(service.reference, service.recent))
            self.respond(404, {"error": "Unknown route"})

    with HTTPServer(("127.0.0.1", args.port), Handler) as server:
        print(f"Listening on http://127.0.0.1:{args.port}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
