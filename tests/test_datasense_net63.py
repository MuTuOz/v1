"""DataSense-63 contract, model shape, preprocessing and app-copy checks (no data files needed)."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pre_pi_app"))
from researchfl.common import CLASSES, FEATURES, MLP, prepare

spec = importlib.util.spec_from_file_location("net63", ROOT / "scripts/38_datasense_net63.py")
net63 = importlib.util.module_from_spec(spec); spec.loader.exec_module(net63)

DROPPED = {"log_data-ranges_avg", "log_data-ranges_max", "log_data-ranges_min",
           "log_data-ranges_std_deviation", "log_data-types_count", "log_interval-messages",
           "log_messages_count", "network_fragmentation-score"}


class TestDataSense63(unittest.TestCase):
    def test_contract_is_schema_minus_exact_8_in_order(self):
        schema = json.loads((ROOT / "flower_subtype_app/seniorfl_subtype/schema.json").read_text())["features"]
        self.assertEqual(schema, FEATURES)
        self.assertEqual(set(net63.DROPPED), DROPPED)
        self.assertEqual(net63.FEATURES63, [f for f in schema if f not in DROPPED])
        self.assertEqual(len(net63.FEATURES63), 63)
        self.assertEqual(len(set(net63.FEATURES63)), 63)
        self.assertFalse(any(f.startswith("log_") for f in net63.FEATURES63))
        self.assertNotIn("network_fragmentation-score", net63.FEATURES63)

    def test_model_shape_63_to_84(self):
        model = MLP(63)
        shapes = [tuple(p.shape) for p in model.parameters()]
        self.assertEqual(shapes, [(64, 63), (64,), (32, 64), (32,), (84, 32), (84,)])
        self.assertEqual(sum(p.numel() for p in model.parameters()), 63 * 64 + 64 + 64 * 32 + 32 + 32 * 84 + 84)
        self.assertEqual(model(torch.zeros(3, 63)).shape, (3, 84))
        self.assertEqual(len(CLASSES), 84)

    def test_preprocessing_on_63_columns_matches_baseline_formula(self):
        row = {f: 0.0 for f in FEATURES}
        row.update({net63.FEATURES63[0]: np.nan, net63.FEATURES63[1]: np.inf, net63.FEATURES63[2]: -5.0,
                    net63.FEATURES63[3]: 1e12, "log_messages_count": 999.0})
        x = prepare(pd.DataFrame([row]), net63.FEATURES63)
        self.assertEqual(x.dtype, torch.float32); self.assertEqual(x.shape, (1, 63))
        self.assertEqual(float(x[0, 0]), 0.0); self.assertEqual(float(x[0, 1]), 0.0)
        self.assertAlmostEqual(float(x[0, 2]), -float(np.log1p(5.0)), places=6)
        self.assertAlmostEqual(float(x[0, 3]), float(np.log1p(1e8)), places=5)  # clipped to 1e8
        # A dropped column cannot leak in: changing it leaves the input unchanged.
        row["log_messages_count"] = -1.0
        torch.testing.assert_close(prepare(pd.DataFrame([row]), net63.FEATURES63), x, rtol=0, atol=0)

    def test_flower_app_copy_matches_researchfl(self):
        h = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
        for name in ["common.py", "client_app.py", "schema.json"]:
            self.assertEqual(h(ROOT / "pre_pi_app/researchfl" / name), h(ROOT / "datasense63_app/researchfl_net63" / name))
        a = (ROOT / "pre_pi_app/researchfl/server_app.py").read_text().splitlines()
        b = (ROOT / "datasense63_app/researchfl_net63/server_app.py").read_text().splitlines()
        diff = [(x, y) for x, y in zip(a, b) if x != y]
        self.assertEqual(len(a), len(b)); self.assertEqual(len(diff), 1)
        self.assertIn("results/datasense_net63_v1", diff[0][1])

    def test_expected_hcm_path_length(self):
        self.assertEqual(net63.EXPECTED_TP_FN, 11782)


if __name__ == "__main__":
    unittest.main()
