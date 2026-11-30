"""CPU regressions for dataset defaults and learned lifecycle parameters."""

import contextlib
import copy
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from score_fusion import AdaptiveLifecycle  # noqa: E402
from server_score_fusion import load_dataset_fusion_config, main  # noqa: E402
from server_train import ROOT  # noqa: E402


class DatasetProfileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_dataset_profiles_only_change_lifecycle_initialization(
        self,
    ):
        common = json.loads(
            (ROOT / "configs/score_fusion_server.json").read_text()
        )
        expected = {
            "ml-100k": [4.0, 8.0, 12.0],
            "amazon_beauty": [1.5, 2.5, 4.0],
            "steam": [2.0, 3.5, 5.0],
            "yelp": [3.0, 5.0, 8.0],
        }
        for dataset, promote in expected.items():
            config, source = load_dataset_fusion_config(dataset)
            self.assertEqual(config["promote"], promote)
            self.assertEqual(source.name, f"score_fusion_{dataset}.json")
            self.assertEqual(
                config["lifecycle_options"]["activity_source"], "raw"
            )
            for key in set(common) - {
                "promote",
                "degrade_gap",
                "lifecycle_options",
            }:
                self.assertEqual(config[key], common[key])
        first, _ = load_dataset_fusion_config("amazon_beauty")
        first["promote"][0] = 99.0
        again, _ = load_dataset_fusion_config("amazon_beauty")
        self.assertEqual(again["promote"][0], 1.5)

    def test_explicit_config_and_cli_overrides_have_clear_precedence(self):
        common_path = ROOT / "configs/score_fusion_server.json"
        original = common_path.read_bytes()
        config, source = load_dataset_fusion_config(
            "amazon_beauty",
            common_path,
            promote=[2.0, 3.0, 5.0],
            degrade_gap=5.0,
            recovery_ratio=0.2,
        )
        self.assertEqual(source, common_path.resolve())
        self.assertEqual(config["promote"], [2.0, 3.0, 5.0])
        self.assertEqual(config["degrade_gap"], 5.0)
        self.assertEqual(config["lifecycle_options"]["recovery_ratio"], 0.2)
        self.assertEqual(original, common_path.read_bytes())
        selected, _ = load_dataset_fusion_config("amazon_beauty", common_path)
        self.assertEqual(selected["promote"], [4.0, 8.0, 12.0])

    def test_invalid_overrides_are_rejected(self):
        for change in (
            dict(promote=[2.0, 1.5, 4.0]),
            dict(promote=[1.0, 2.0, 3.0]),
            dict(promote=[2.0, 3.0, float("nan")]),
            dict(degrade_gap=0.0),
            dict(recovery_ratio=1.0),
            dict(recovery_ratio=0.0),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                load_dataset_fusion_config("steam", **change)
        with self.assertRaises(ValueError):
            load_dataset_fusion_config("unknown")

    def test_promotion_gap_recovery_and_activity_parameters_really_update(
        self,
    ):
        config, _ = load_dataset_fusion_config("amazon_beauty")
        module = AdaptiveLifecycle(
            4,
            2,
            config["promote"],
            config["degrade_gap"],
            options=config["lifecycle_options"],
        )
        parameters = [
            module.raw_promote,
            module.raw_gap,
            module.raw_recovery_ratio,
            module.activity_up_base,
            module.raw_activity_up_steps,
        ]
        original = [p.detach().clone() for p in parameters]
        promote, gap, recovery = module.thresholds()
        pars = module.learned_parameters()
        # Direct transformed-parameter objective verifies these are optimized,
        # not immutable JSON constants. End-to-end surrogate tests already
        # exist.
        objective = (
            promote.sum() + gap + recovery.sum() + pars["activity_up"].sum()
        )
        optimizer = torch.optim.Adam(module.parameters(), lr=0.01)
        objective.backward()
        optimizer.step()
        for before, parameter in zip(original, parameters):
            self.assertTrue(torch.isfinite(parameter.grad).all())
            self.assertFalse(torch.equal(before, parameter.detach()))
        p, g, r = module.thresholds()
        self.assertTrue(bool((p[1:] > p[:-1]).all()))
        self.assertTrue(bool((r < p).all()))
        self.assertGreater(float(g), 1.0)

    def test_sparse_initialization_does_not_mature_one_burst(
        self,
    ):
        for dataset in ("amazon_beauty", "steam", "yelp"):
            config, _ = load_dataset_fusion_config(dataset)
            module = AdaptiveLifecycle(
                4,
                2,
                config["promote"],
                config["degrade_gap"],
                options=config["lifecycle_options"],
            )
            x = F.one_hot(torch.zeros(1, 100, dtype=torch.long), 2).float()
            _, stats = module.state_from_assignments(
                x, torch.ones(1, 100, dtype=torch.bool)
            )
            self.assertLessEqual(int(stats["historical_peak"][0, 0]), 2)
            self.assertTrue(
                torch.equal(stats["event_weights"][0, 4:, 0], torch.zeros(96))
            )

    def test_cli_audits_dataset_overrides_without_training(
        self,
    ):
        data = dict(
            smap={str(i): i for i in range(1, 33)},
            train={1: [1, 2, 3]},
            val={1: [4]},
            test={1: [5]},
        )
        with (
            tempfile.TemporaryDirectory() as folder,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            with (
                patch(
                    "server_score_fusion.load_full_dataset",
                    return_value=(data, {}),
                ),
                patch("server_score_fusion.digest", return_value="fixture"),
                patch("server_score_fusion.run_pipeline") as training,
                patch.object(
                    sys,
                    "argv",
                    [
                        "main.py",
                        "--dataset",
                        "amazon_beauty",
                        "--output",
                        folder,
                        "--check_data",
                        "--promote",
                        "2",
                        "3",
                        "5",
                        "--recovery_ratio",
                        ".2",
                    ],
                ),
            ):
                main()
            saved = json.loads((Path(folder) / "data_audit.json").read_text())
            self.assertTrue(
                saved["fusion_config_source"].endswith(
                    "score_fusion_amazon_beauty.json"
                )
            )
            self.assertEqual(
                saved["fusion_initial_config"]["promote"], [2.0, 3.0, 5.0]
            )
            self.assertEqual(
                saved["fusion_initial_config"]["lifecycle_options"][
                    "recovery_ratio"
                ],
                0.2,
            )
            self.assertFalse(saved["training_started"])
            training.assert_not_called()


if __name__ == "__main__":
    unittest.main()
