"""Проверки группировки исходников и метрик при малом FPR."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from eval_joint_transfer import joint_split
from metrics import compute_metrics, pick_threshold
from splits import leakage_report, loco_split


class ProtocolTests(unittest.TestCase):
    def test_second_source_connects_domains(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("alb_id_01", "alb_id_02", "alb_id_01_fake_6_1", "alb_id_02_frame_03"):
                (root / f"{name}.jpg").touch()
            templates = [
                {"path": root / "alb_id_01.jpg", "doc_id": "alb_id_01", "label": 0},
                {"path": root / "alb_id_02.jpg", "doc_id": "alb_id_02", "label": 0},
                {"path": root / "alb_id_01_fake_6_1.jpg", "doc_id": "alb_id_01_fake_6_1",
                 "label": 1, "src": "alb_id_01.jpg", "second_src": "alb_id_02.jpg"},
            ]
            camera = [{"path": root / "alb_id_02_frame_03.jpg", "label": 0}]
            rows = joint_split(templates, camera, seed=42)
            self.assertEqual(len({row["group_id"] for row in rows}), 1)
            self.assertEqual(len({row["split"] for row in rows}), 1)

    def test_audit_and_country_holdout_include_second_source(self):
        rows = [
            {"src": "alb_id_02.jpg", "group_id": "linked", "country": "alb", "label": 0},
            {"src": "fin_id_01.jpg", "second_src": "alb_id_02.jpg", "group_id": "linked",
             "country": "fin", "label": 1},
            {"src": "lva_id_02.jpg", "group_id": "other", "country": "lva", "label": 0},
        ]
        self.assertEqual(leakage_report(rows, [0], [1])["n_leaked"], 1)
        train, val, test = loco_split(rows, ["fin"])
        self.assertEqual(test, [1])
        self.assertNotIn(0, train + val)

    def test_roc_keeps_feasible_empirical_points(self):
        labels = [1, 0, 1, 0, 1, 0] + [0] * 197
        scores = [.9, .9, .8, .8, .7, .7] + [.1] * 197
        metrics = compute_metrics(np.array(labels), np.array(scores), .8)
        self.assertAlmostEqual(metrics["fnr_at_fpr_1pct"], 1 / 3)
        self.assertEqual(pick_threshold([0, 1], [.1, .9]), .9)
        self.assertGreater(pick_threshold([0, 1], [.9, .1]), 1.0)
        with self.assertRaises(ValueError):
            pick_threshold([0, 0], [.3, .7])


if __name__ == "__main__":
    unittest.main()
