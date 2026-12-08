"""Baseline-aligned evaluation RNG and score-margin window regressions."""

import json
import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
from server_train import (  # noqa: E402
    build_model,
    eval_loader,
    model_args,
    seed_all,
)
from src.experiments.training import fm_scores, split_history  # noqa: E402
from src.experiments.verification import frozen_candidate  # noqa: E402
from src.interest.window import window_rerank  # noqa: E402


class MarginWindowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_inference_scores_match_protected_loader_random_stream(self):
        data = {
            "smap": {i: i for i in range(1, 25)},
            "train": {8: [1, 2], 101: [2, 3]},
            "val": {8: [3], 101: [4]},
            "test": {8: [4], 101: [5]},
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
            eval_batch_size=1,
        )
        args = model_args(config, data, "baseline", 1998, "cpu")
        model = build_model(args).eval()
        histories, _ = split_history(data, "val")
        seed_all(123)
        state = torch.get_rng_state().clone()
        actual = fm_scores(model, histories, args)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        loader = eval_loader(data, args, "val")
        seed_all(args.random_seed + 10000)
        expected = []
        with torch.no_grad():
            for tokens, labels in loader:
                values = model.fm_rep_pre(
                    model(tokens, labels, train_flag=False)[1]
                )
                values[:, 0] = -torch.inf
                expected.append(values)
        self.assertTrue(torch.equal(actual, torch.cat(expected)))

    def test_margin_mode_preserves_a_high_confidence_head(self):
        scores = torch.cat(
            (torch.tensor([-torch.inf, 100.0]), torch.arange(39.0, 0.0, -1))
        ).unsqueeze(0)
        categories = torch.zeros(41, 2)
        categories[1, 0] = 1
        categories[2:, 1] = 1
        probability = torch.tensor([[0.0, 1.0]])
        equal_rank = window_rerank(scores, probability, categories, 0.25, 40)
        margin = window_rerank(
            scores, probability, categories, 0.25, 40, preserve_margins=True
        )
        self.assertNotEqual(int(equal_rank.argmax(1)), 1)
        self.assertEqual(int(margin.argmax(1)), 1)
        self.assertTrue(
            torch.equal(
                window_rerank(
                    scores,
                    probability,
                    categories,
                    0.0,
                    40,
                    preserve_margins=True,
                ),
                scores,
            )
        )

    def test_margin_mode_can_promote_candidate_beyond_twenty(self):
        scores = -torch.arange(41.0).unsqueeze(0)
        scores[:, 0] = -torch.inf
        categories = torch.zeros(41, 2)
        categories[1:21, 0] = 1
        categories[21:, 1] = 1
        result = window_rerank(
            scores,
            torch.tensor([[0.0, 1.0]]),
            categories,
            0.5,
            40,
            preserve_margins=True,
        )
        self.assertTrue(bool((result.topk(20).indices == 21).any()))

    def test_seed_verifier_applies_frozen_margin_mode(self):
        scores = torch.cat(
            (torch.tensor([-torch.inf, 100.0]), torch.arange(39.0, 0.0, -1))
        ).unsqueeze(0)
        categories = torch.zeros(41, 2)
        categories[1, 0] = 1
        categories[2:, 1] = 1
        frozen = {
            "fusion_family": "FMRec_NFGCL_fusion",
            "fm_graph_weight": 0.0,
            "window": {
                "window": 2,
                "weight": 0.25,
                "signal": "probability",
                "preserve_margins": True,
            },
        }
        _, actual = frozen_candidate(
            scores,
            scores,
            [[2, 3]],
            categories,
            torch.tensor([0.0, 1.0]),
            frozen,
            40,
        )
        self.assertEqual(int(actual.argmax(1)), 1)
