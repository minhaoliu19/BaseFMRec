"""Check policy-only selection, strict fallback and optimizer resume."""

import contextlib
import copy
import io
import json
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from server_nfgcl_fmrec import train_adapter  # noqa: E402
from server_train import (  # noqa: E402
    build_model,
    load_checkpoint,
    model_args,
    seed_all,
)


class AdapterCheckpointPolicyTests(unittest.TestCase):
    """Use scripted development metrics and real tiny optimizer updates."""

    def setUp(self):
        torch.set_num_threads(1)
        self.data = {
            "smap": {i: i for i in range(1, 25)},
            "train": {8: [1, 2, 3], 101: [2, 3, 4]},
            "val": {8: [4], 101: [5]},
            "test": {8: [5], 101: [6]},
        }
        config = json.loads(
            (ROOT / "configs/server_native128.json").read_text()
        )
        config.update(
            hidden_size=8,
            max_len=4,
            num_blocks=2,
            last=1,
            sample_N=2,
            batch_size=2,
        )
        self.args = model_args(config, self.data, "baseline", 1998, "cpu")
        seed_all(17)
        self.base = build_model(self.args).requires_grad_(False).eval()
        self.items = torch.randn(25, 8)
        self.floor = {"HR@20": 100.0, "NDCG@20": 4.0}
        self.epochs = [
            {"HR@20": 50.0, "NDCG@20": 6.0},
            {"HR@20": 100.0, "NDCG@20": 5.0},
            {"HR@20": 100.0, "NDCG@20": 4.5},
        ]

    def run_policy(self, output, policy, epochs, metrics, baseline=None):
        """Keep data/seed/optimizer identical while scripting validation."""
        cli = SimpleNamespace(
            seed=1998,
            adapter_lr=0.001,
            hybrid_epochs=epochs,
            adapter_checkpoint_policy=policy,
        )
        values = torch.zeros(2, 25)
        values[:, 0] = -torch.inf
        with (
            patch("server_nfgcl_fmrec.fm_scores", return_value=values),
            patch("server_nfgcl_fmrec.metric", side_effect=metrics),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            return train_adapter(
                self.base if baseline is None else baseline,
                self.items,
                self.data,
                self.args,
                cli,
                output,
                time.monotonic() + 60,
                "same-trajectory-signature",
            )

    def assert_model_states_equal(self, first, second):
        self.assertEqual(set(first), set(second))
        for key in first:
            self.assertTrue(torch.equal(first[key], second[key]), key)

    def test_hr_floor_changes_choice_but_not_training_or_original_control(
        self,
    ):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _, original = self.run_policy(root / "old", "ndcg", 3, self.epochs)
            _, selected = self.run_policy(
                root / "new", "hr_floor", 3, [self.floor] + self.epochs
            )
            self.assertEqual(original["best_epoch"], 1)
            self.assertEqual(selected["best_epoch"], 2)
            self.assertEqual(selected["ndcg_only_best_epoch"], 1)
            self.assert_model_states_equal(
                load_checkpoint(root / "old/latest.pt")["model"],
                load_checkpoint(root / "new/latest.pt")["model"],
            )
            self.assert_model_states_equal(
                load_checkpoint(root / "old/best.pt")["model"],
                load_checkpoint(root / "new/ndcg_best.pt")["model"],
            )
            self.assertNotIn(
                "selection_policy", load_checkpoint(root / "old/latest.pt")
            )

    def test_infeasible_epochs_keep_exact_zero_gate_and_reject_changed_base(
        self,
    ):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model, selected = self.run_policy(
                root, "hr_floor", 1, [self.floor, self.epochs[0]]
            )
            self.assertEqual(selected["best_epoch"], 0)
            self.assertTrue(selected["zero_gate_fallback_selected"])
            self.assertEqual(model.core.item_embeddings.raw_gate.item(), 0)
            self.assertTrue(
                torch.equal(
                    model.core.item_embeddings.weight,
                    self.base.item_embeddings.weight,
                )
            )
            altered = copy.deepcopy(self.base)
            with torch.no_grad():
                altered.item_embeddings.weight[1, 0] += 0.01
            with self.assertRaisesRegex(ValueError, "baseline changed"):
                self.run_policy(root, "hr_floor", 2, [self.floor], altered)

    def test_hr_floor_resume_matches_full_training_and_selection(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _, full = self.run_policy(
                root / "full", "hr_floor", 3, [self.floor] + self.epochs
            )
            self.run_policy(
                root / "resume",
                "hr_floor",
                2,
                [self.floor] + self.epochs[:2],
            )
            _, resumed = self.run_policy(
                root / "resume",
                "hr_floor",
                3,
                [self.floor, self.epochs[2]],
            )
            self.assertEqual(full["best_epoch"], resumed["best_epoch"])
            self.assertEqual(full["validation"], resumed["validation"])
            for checkpoint in ("latest.pt", "best.pt", "ndcg_best.pt"):
                self.assert_model_states_equal(
                    load_checkpoint(root / "full" / checkpoint)["model"],
                    load_checkpoint(root / "resume" / checkpoint)["model"],
                )

    def test_resume_restores_both_choices_from_complete_epoch_boundary(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.run_policy(
                root, "hr_floor", 2, [self.floor] + self.epochs[:2]
            )
            committed = load_checkpoint(root / "latest.pt")
            for name in ("best.pt", "ndcg_best.pt"):
                future = load_checkpoint(root / name)
                future["epoch"] = 999
                torch.save(future, root / name)
            self.run_policy(root, "hr_floor", 2, [self.floor])
            self.assertEqual(load_checkpoint(root / "best.pt")["epoch"], 2)
            self.assertEqual(
                load_checkpoint(root / "ndcg_best.pt")["epoch"], 1
            )
            self.assert_model_states_equal(
                committed["hr_floor_best"]["model"],
                load_checkpoint(root / "best.pt")["model"],
            )
