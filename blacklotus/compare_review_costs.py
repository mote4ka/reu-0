"""Price the published five-week review decisions under the same scenarios for every model."""

import csv
import json
import sys

from .checkpoint_decisions import SCENARIOS
from .paths import PROJECT_ROOT


def main():
    source = PROJECT_ROOT / "docs" / "results" / "checkpoint-2-preview-comparison.json"
    comparison = json.loads(source.read_text(encoding="utf-8"))
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["linking", "model", "queue", "reviewed", "linked", "missed_linked",
                     *(f"net_rub_{name}" for name in SCENARIOS)])
    for linking in ("current", "date_checked"):
        totals = comparison[f"temporal_{linking}_linking"]["totals"]
        for model, counts in totals.items():
            for queue in ("fifo", "priority"):
                reviewed = counts[f"{queue}_checked"]
                linked = counts[queue]
                net = [scenario.amounts(reviewed, linked)["net_rub"] for scenario in SCENARIOS.values()]
                writer.writerow([linking, model, queue, reviewed, linked, counts["complaints"] - linked, *net])


if __name__ == "__main__":
    main()
