import base64
import gzip
import json
import unittest
from ast import Assign, Constant, Name, parse, walk
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

from blacklotus.context_drift import monitor_stream
from blacklotus.paths import PROJECT_ROOT


class ContextDriftTests(unittest.TestCase):
    def test_vendor_coverage_local_day_boundary_and_channel_mix(self):
        start = datetime(2026, 9, 1, 21, tzinfo=timezone.utc)  # Midnight in Moscow

        def decision(offset, channel, score=None, version=None):
            op = SimpleNamespace(received_at=start + timedelta(days=offset), channel=channel)
            return SimpleNamespace(operation=op, features=SimpleNamespace(vendor_score=score, vendor_version=version))

        rows = [decision(i, "web") for i in range(8)]
        rows.extend([decision(8, "pos", 0.0, "v2"), decision(8, "api"), decision(9, "pos", .3, "v3")])
        report, first_seen = monitor_stream(rows)
        self.assertEqual(report[0]["day"], "2026-09-02")
        self.assertIsNone(report[0]["vendor_coverage"])
        self.assertIsNone(report[0]["channel_total_variation_vs_prior_7d"])
        self.assertEqual(report[8]["channel_total_variation_vs_prior_7d"], 1.)
        self.assertEqual(report[8]["vendor_median"], 0.)
        self.assertEqual(report[8]["vendor_coverage"], .5)
        self.assertEqual(first_seen["v3"], "2026-09-11T00:00:00+03:00")

    def test_standalone_notebook_uses_the_same_model_code_as_the_cli(self):
        notebook = json.loads((PROJECT_ROOT / "notebooks/blacklotus_submission.ipynb").read_text())
        assignments = (node for cell in notebook["cells"] if cell["cell_type"] == "code"
                       for node in walk(parse("".join(cell["source"]))) if isinstance(node, Assign))
        value = next(node.value for node in assignments
                     if any(isinstance(t, Name) and t.id == "packed_sources" for t in node.targets))
        self.assertIsInstance(value, Constant)
        sources = json.loads(gzip.decompress(base64.b64decode(value.value)))
        self.assertEqual(set(sources), {"payment_context.py", "relationship_features.py", "multilayer.py",
                                        "velocity.py", "compare_models.py"})
        for name, source in sources.items():
            self.assertEqual(source, (PROJECT_ROOT / "blacklotus" / name).read_text())
