"""Regressions for graph math, frozen flow adapters and causal reranking."""

import contextlib
import hashlib
import io
import json
import pickle
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from nfgcl_fmrec import (  # noqa: E402
    NFGCL,
    GraphFMRec,
    PositiveAwareNFGCL,
    calibrated_mix,
    cluster_categories,
    normalized_graph,
    shuffle_observed_categories,
    uicc,
    uniformity,
    window_confidence,
    window_probabilities,
    window_rerank,
    window_residual,
)
from server_nfgcl_fmrec import (  # noqa: E402
    crop_data,
    main,
    metric,
    split_history,
)
from server_train import ROOT, build_model, model_args, seed_all  # noqa: E402


class GraphWindowTests(unittest.TestCase):
    """Check behaviors that would otherwise invalidate the experiment."""

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_routing_shuffle_preserves_multiset_padding_cold_rows_and_rng(
        self,
    ):
        categories = torch.full((9, 4), 0.25)
        categories[0] = 0
        categories[1:5] = torch.eye(4)
        counts = torch.tensor([0, 4, 2, 1, 3, 0, 0, 0, 0])
        original = categories.clone()
        state = torch.get_rng_state().clone()
        shuffled = shuffle_observed_categories(categories, counts, 17)
        self.assertTrue(torch.equal(torch.get_rng_state(), state))
        self.assertTrue(torch.equal(categories, original))
        self.assertFalse(torch.equal(shuffled[1:5], original[1:5]))
        self.assertTrue(torch.equal(shuffled[0], original[0]))
        self.assertTrue(torch.equal(shuffled[5:], original[5:]))
        self.assertEqual(
            sorted(shuffled[1:5].argmax(-1).tolist()), [0, 1, 2, 3]
        )
        self.assertTrue(
            torch.equal(
                shuffled, shuffle_observed_categories(categories, counts, 17)
            )
        )

    def test_routing_shuffle_with_no_observed_items_is_exact(self):
        categories = torch.tensor([[0.0, 0.0], [0.5, 0.5]])
        self.assertTrue(
            torch.equal(
                shuffle_observed_categories(categories, torch.zeros(2), 17),
                categories,
            )
        )

    def test_routing_shuffle_rejects_malformed_counts_and_seed(self):
        categories = torch.tensor([[0.0, 0.0], [1.0, 0.0]])
        for counts, seed in (
            (torch.zeros(3), 17),
            (torch.tensor([0.0, -1.0]), 17),
            (torch.tensor([0.0, float("nan")]), 17),
            (torch.ones(2), -1),
            (torch.ones(2), True),
        ):
            with self.assertRaises(ValueError):
                shuffle_observed_categories(categories, counts, seed)

    def test_prior_tv_confidence_bounds_and_empty_history(self):
        prior = torch.tensor([0.75, 0.25])
        probabilities = torch.tensor([[0.75, 0.25], [0.0, 1.0]])
        self.assertTrue(
            torch.equal(
                window_confidence(probabilities, prior),
                torch.tensor([0.0, 0.75]),
            )
        )
        categories = torch.tensor([[0.0, 0.0], [1.0, 0.0]])
        empty = window_probabilities([[], [0]], categories, 10, prior)
        self.assertTrue(
            torch.equal(window_confidence(empty, prior), torch.zeros(2))
        )

    def test_prior_residual_is_neutral_and_signed_not_probability(self):
        prior = torch.tensor([0.75, 0.25])
        p = torch.tensor([[0.75, 0.25], [0.0, 1.0]])
        residual = window_residual(p, prior)
        self.assertTrue(
            torch.equal(residual, torch.tensor([[0.0, 0.0], [-0.75, 0.75]]))
        )
        self.assertTrue(torch.equal(residual.sum(-1), torch.zeros(2)))
        with self.assertRaises(ValueError):
            window_residual(torch.tensor([[0.0, 0.0]]), prior)

    def test_prior_residual_removes_global_only_category_boost(self):
        scores = -torch.arange(41.0).unsqueeze(0)
        scores[:, 0] = -torch.inf
        categories = torch.zeros(41, 2)
        categories[1:, 1] = 1
        categories[21] = torch.tensor([1.0, 0.0])
        prior = torch.tensor([0.9, 0.1])
        p = prior.unsqueeze(0)
        raw = window_rerank(scores, p, categories, 0.8, 30)
        centered = window_rerank(
            scores, window_residual(p, prior), categories, 0.8, 30
        )
        self.assertEqual(raw.argmax().item(), 21)
        self.assertTrue(
            torch.equal(
                centered.argsort(descending=True),
                scores.argsort(descending=True),
            )
        )

    def test_prior_residual_can_promote_a_growing_category_from_rank21(self):
        scores = -torch.arange(41.0).unsqueeze(0)
        scores[:, 0] = -torch.inf
        categories = torch.zeros(41, 2)
        categories[1:, 0] = 1
        categories[21] = torch.tensor([0.0, 1.0])
        residual = window_residual(
            torch.tensor([[0.1, 0.9]]), torch.tensor([0.9, 0.1])
        )
        result = window_rerank(scores, residual, categories, 0.8, 30)
        self.assertEqual(result.argmax().item(), 21)
        self.assertTrue(torch.isneginf(result[:, 0]).all())
        self.assertEqual(
            result.argsort(descending=True)[0, 30:].tolist(),
            scores.argsort(descending=True)[0, 30:].tolist(),
        )

    def test_prior_tv_confidence_rejects_invalid_distributions(self):
        prior = torch.tensor([0.5, 0.5])
        for bad in (
            torch.tensor([[0.5, float("nan")]]),
            torch.tensor([[-0.5, 1.5]]),
            torch.tensor([[0.5, 0.3]]),
            torch.tensor([0.5, 0.5]),
        ):
            with self.assertRaises(ValueError):
                window_confidence(bad, prior)

    def test_confidence_zero_exact_backoff_and_one_legacy_order(self):
        scores = -torch.arange(41.0).repeat(2, 1)
        scores[:, 0] = -torch.inf
        categories = torch.zeros(41, 2)
        categories[1:, 0] = 1
        categories[21] = torch.tensor([0.0, 1.0])
        probabilities = torch.tensor([[0.0, 1.0], [0.0, 1.0]])
        for margins in (False, True):
            legacy = window_rerank(
                scores,
                probabilities,
                categories,
                0.8,
                30,
                preserve_margins=margins,
            )
            result = window_rerank(
                scores,
                probabilities,
                categories,
                0.8,
                30,
                preserve_margins=margins,
                confidence=torch.tensor([0.0, 1.0]),
            )
            self.assertTrue(torch.equal(result[0], scores[0]))
            self.assertTrue(torch.equal(result[1], legacy[1]))
            self.assertEqual(result[1].argmax().item(), 21)
            self.assertTrue(torch.isneginf(result[:, 0]).all())
            self.assertEqual(
                result[1].argsort(descending=True)[30:].tolist(),
                scores[1].argsort(descending=True)[30:].tolist(),
            )

    def test_confidence_rejects_invalid_user_weights(self):
        scores = -torch.arange(25.0).unsqueeze(0)
        probabilities = torch.tensor([[1.0, 0.0]])
        categories = torch.zeros(25, 2)
        categories[1:, 0] = 1
        for invalid in ([float("nan")], [-0.1], [1.1], [0.2, 0.3]):
            with self.assertRaises(ValueError):
                window_rerank(
                    scores,
                    probabilities,
                    categories,
                    0.25,
                    24,
                    confidence=torch.tensor(invalid),
                )

    def test_graph_uses_only_training_edges_and_excludes_padding(self):
        graph, pairs, users = normalized_graph({8: [1, 2, 1], 3: [2, 3]}, 5)
        self.assertEqual(users, [3, 8])
        self.assertEqual(len(pairs), 4)
        dense = graph.to_dense()
        self.assertTrue(torch.equal(dense, dense.T))
        self.assertEqual(dense[2].count_nonzero(), 0)  # padding node
        self.assertEqual(dense[6].count_nonzero(), 0)  # unseen item 4
        self.assertAlmostEqual(dense[0, 4].item(), 0.5, places=6)

    def test_original_uicc_and_uniformity_equations_match(self):
        seed_all(37)
        left, right = torch.randn(5, 4), torch.randn(5, 4)
        matrix = F.normalize(left, dim=1) @ F.normalize(right, dim=1).T
        reference = (
            (matrix.diagonal() - 1).square().sum()
            + 0.1 * (matrix.square().sum() - matrix.diagonal().square().sum())
        ) / 5
        self.assertTrue(torch.allclose(uicc(left, right, 0.1), reference))
        distances = torch.pdist(F.normalize(left, dim=1)).square()
        self.assertTrue(
            torch.allclose(
                uniformity(left), (-2 * distances).exp().mean().log()
            )
        )
        single = torch.randn(1, 4, requires_grad=True)
        value = uniformity(single)
        value.backward()
        self.assertEqual(value.item(), 0)
        self.assertTrue(torch.isfinite(single.grad).all())

    def test_positive_mask_removes_only_known_training_conflicts(self):
        graph, _, _ = normalized_graph({1: [1, 2], 2: [2, 3]}, 24)
        model = PositiveAwareNFGCL(graph, 2, 24, dimension=8)
        pairs = torch.tensor([[0, 1], [1, 2], [0, 2], [1, 3]])
        mask = model.positive_mask(pairs)
        self.assertTrue(bool(mask[0, 2]))
        self.assertFalse(bool(mask[0, 3]))
        left = torch.eye(4, requires_grad=True)
        original = uicc(left, left + 0.3, 0.1)
        aware = uicc(left, left + 0.3, 0.1, mask)
        self.assertLess(aware.item(), original.item())
        aware.backward()
        self.assertTrue(torch.isfinite(left.grad).all())
        self.assertEqual(NFGCL(graph, 2, 24, 8).positive_mask(pairs), None)

    def test_graph_loss_handles_duplicate_ids_and_singleton_batches(self):
        graph, pairs, _ = normalized_graph({1: [1, 2], 2: [2, 3]}, 24)
        model = NFGCL(graph, 2, 24, dimension=8)
        for batch in (pairs, pairs[:1], pairs[[0, 0, 1]]):
            model.zero_grad(set_to_none=True)
            loss = model(batch)
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            self.assertTrue(torch.isfinite(model.embedding.weight.grad).all())

    def test_positive_lookup_keeps_large_catalog_adjacency_sparse(self):
        graph, pairs, _ = normalized_graph({1: [1, 60000], 2: [2, 3]}, 60000)
        with patch.object(
            torch.Tensor,
            "to_dense",
            side_effect=AssertionError("Full graph must not be densified"),
        ):
            model = PositiveAwareNFGCL(graph, 2, 60000, dimension=4)
            mask = model.positive_mask(pairs)
        expected = torch.tensor(
            [
                [True, True, False, False],
                [True, True, False, False],
                [False, False, True, True],
                [False, False, True, True],
            ]
        )
        self.assertTrue(torch.equal(mask, expected))

    def test_crop_preserves_original_catalog_and_holdouts(self):
        data = {
            "smap": {i: i for i in range(1, 25)},
            "train": {u: list(range(1, 12)) for u in range(5)},
            "val": {u: [12] for u in range(5)},
            "test": {u: [13] for u in range(5)},
        }
        original = list(data["train"][0])
        cropped = crop_data(data, 3, 4, 8)
        self.assertEqual(len(cropped["train"]), 3)
        self.assertEqual(cropped["smap"], data["smap"])
        self.assertEqual(data["train"][0], original)
        for user in cropped["train"]:
            self.assertEqual(cropped["train"][user], [8, 9, 10, 11])
            self.assertEqual(cropped["test"][user], [13])
        histories, labels = split_history(cropped, "test")
        self.assertTrue(all(h[-1] == 12 and 13 not in h for h in histories))
        self.assertTrue((labels == 13).all())

    def test_adapter_zero_gate_matches_baseline_and_gradients_are_scoped(self):
        data = {
            "smap": {i: i for i in range(1, 25)},
            "train": {1: [1, 2], 2: [2, 3]},
            "val": {1: [3], 2: [4]},
            "test": {1: [4], 2: [5]},
        }
        config = json.loads(
            (ROOT / "configs/server_native128.json").read_text()
        )
        config.update(
            hidden_size=8, num_blocks=2, last=1, max_len=4, sample_N=2
        )
        args = model_args(config, data, "baseline", 77, "cpu")
        base = build_model(args).eval()
        original = {k: v.clone() for k, v in base.state_dict().items()}
        hybrid = GraphFMRec(base, torch.randn(25, 8)).train()
        tokens = torch.tensor([[0, 0, 1, 2], [0, 0, 2, 3]])
        labels = torch.tensor([[3], [4]])
        seed_all(78)
        expected = base(tokens, labels, train_flag=False)[1]
        seed_all(78)
        actual = hybrid(tokens, labels, train_flag=False)[1]
        self.assertTrue(torch.equal(expected, actual))
        self.assertFalse(hybrid.core.training)
        result = hybrid(tokens, labels, train_flag=True)
        loss = (
            result[4]
            + 0.2 * hybrid.loss_fm_ce(result[1], labels)
            + 0.4 * result[0]
        )
        loss.backward()
        gate = hybrid.core.item_embeddings.raw_gate
        self.assertTrue(torch.isfinite(gate.grad))
        self.assertNotEqual(gate.grad.item(), 0)
        for name, parameter in hybrid.named_parameters():
            if (
                "item_embeddings.projection" not in name
                and "raw_gate" not in name
            ):
                self.assertIsNone(parameter.grad, name)
        self.assertTrue(
            all(
                torch.equal(v, base.state_dict()[k])
                for k, v in original.items()
            )
        )

    def test_window_probability_is_causal_normalized_and_handles_cold_history(
        self,
    ):
        categories = torch.tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
        prior = torch.tensor([0.5, 0.5])
        result = window_probabilities([[1, 1, 2], []], categories, 2, prior)
        self.assertTrue(torch.allclose(result.sum(1), torch.ones(2)))
        self.assertTrue(((result >= 0) & (result <= 1)).all())
        self.assertTrue(torch.equal(result[1], prior))
        changed_old_history = window_probabilities(
            [[2, 1, 2]], categories, 2, prior
        )
        self.assertTrue(torch.equal(result[:1], changed_old_history))

    def test_reranking_promotes_outside_top20_only_from_candidate_pool(self):
        scores = torch.arange(41, dtype=torch.float).neg().unsqueeze(0)
        scores[0, 0] = -torch.inf
        categories = torch.zeros(41, 2)
        categories[1:21, 0] = 1
        categories[21:, 1] = 1
        probabilities = torch.tensor([[0.0, 1.0]])
        reranked = window_rerank(scores, probabilities, categories, 0.5, 40)
        self.assertGreater(metric(reranked, torch.tensor([21]))["HR@20"], 0)
        limited = window_rerank(scores, probabilities, categories, 0.5, 20)
        self.assertEqual(metric(limited, torch.tensor([21]))["HR@20"], 0)
        self.assertTrue(
            torch.equal(
                window_rerank(scores, probabilities, categories, 0, 40), scores
            )
        )
        self.assertTrue(
            torch.equal(calibrated_mix(scores, scores.flip(1), 0), scores)
        )

    def test_categories_do_not_fit_unobserved_item_vectors(self):
        counts = torch.tensor([0.0, 1.0, 1.0, 1.0, 1.0, 0.0])
        vectors = torch.randn(6, 4)
        membership, first = cluster_categories(vectors, counts, 2)
        self.assertTrue(torch.equal(membership[5], torch.tensor([0.5, 0.5])))
        self.assertTrue(torch.equal(membership[0], torch.zeros(2)))
        vectors[5] = 999
        _, second = cluster_categories(vectors, counts, 2)
        self.assertTrue(torch.equal(first, second))

    def test_frozen_pipeline_opens_test_once_without_retraining(self):
        data = {
            "smap": {i: i for i in range(1, 25)},
            "train": {u: list(range(1, 12)) for u in range(4)},
            "val": {u: [12] for u in range(4)},
            "test": {u: [13] for u in range(4)},
        }
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            folder = root / "data" / "ml-100k"
            folder.mkdir(parents=True)
            with (folder / "dataset.pkl").open("wb") as stream:
                pickle.dump(data, stream)
            output = root / "run"
            command = [
                "pilot",
                "--data_dir",
                str(root / "data"),
                "--output",
                str(output),
                "--users",
                "4",
                "--max_train",
                "8",
                "--dimension",
                "8",
                "--smoke",
                "--epochs",
                "2",
                "--graph_epochs",
                "2",
                "--hybrid_epochs",
                "2",
                "--categories",
                "2",
                "--pool",
                "20",
                "--budget_minutes",
                "1",
                "--threads",
                "1",
            ]
            with (
                patch.object(sys, "argv", command),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                main()
            self.assertFalse((output / "test_result.json").exists())
            before = {
                stage: hashlib.sha256(
                    (output / stage / "latest.pt").read_bytes()
                ).hexdigest()
                for stage in ("baseline", "nfgcl", "graph_fm")
            }
            with (
                patch.object(sys, "argv", command + ["--evaluate_test"]),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                main()
            report = json.loads((output / "test_result.json").read_text())
            self.assertTrue(report["selection_frozen"])
            for stage, expected in before.items():
                self.assertEqual(
                    hashlib.sha256(
                        (output / stage / "latest.pt").read_bytes()
                    ).hexdigest(),
                    expected,
                )
            test_hash = hashlib.sha256(
                (output / "test_scores.pt").read_bytes()
            ).hexdigest()
            with (
                patch.object(sys, "argv", command + ["--evaluate_test"]),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                main()
            self.assertEqual(
                hashlib.sha256(
                    (output / "test_scores.pt").read_bytes()
                ).hexdigest(),
                test_hash,
            )


if __name__ == "__main__":
    unittest.main()
