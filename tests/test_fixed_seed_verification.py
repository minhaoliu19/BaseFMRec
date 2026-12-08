"""Check population preservation and frozen hyperparameter application."""

import contextlib
import hashlib
import io
import json
import pickle
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))
from nfgcl_fmrec import window_probabilities, window_rerank  # noqa: E402
from server_nfgcl_fmrec import crop_data  # noqa: E402
from server_nfgcl_fmrec import metric  # noqa: E402
from verify_window_seed import audit_gate_summary  # noqa: E402
from verify_window_seed import development_gate  # noqa: E402
from verify_window_seed import execute  # noqa: E402
from verify_window_seed import frozen_candidate  # noqa: E402


class FixedSeedTests(unittest.TestCase):
    def test_every_additional_control_is_required_and_unassessed_is_null(self):
        metrics = {
            "FMRec": {"HR@20": 10.0, "NDCG@20": 4.0},
            "Frozen_window": {"HR@20": 11.0, "NDCG@20": 5.0},
            "Frozen_reference_window": {"HR@20": 10.0, "NDCG@20": 4.5},
            "extra1": {"HR@20": 11.0, "NDCG@20": 5.1},
            "extra2": {"HR@20": 10.0, "NDCG@20": 4.8},
        }
        names = ("extra1", "extra2")
        self.assertTrue(development_gate(metrics, True))
        self.assertFalse(development_gate(metrics, True, names))
        summary = audit_gate_summary(metrics, True, names)
        self.assertTrue(summary["baseline"])
        self.assertTrue(summary["reference"])
        self.assertFalse(summary["all_required"])
        self.assertFalse(summary["additional_references"]["extra1"])
        metrics["extra1"]["NDCG@20"] = 4.9
        self.assertTrue(development_gate(metrics, True, names))
        metrics["extra2"]["HR@20"] = 12.0
        self.assertFalse(development_gate(metrics, True, names))
        self.assertEqual(
            audit_gate_summary(None, True, names)["additional_references"],
            {"extra1": None, "extra2": None},
        )
        del metrics["extra2"]
        with self.assertRaisesRegex(ValueError, "additional reference"):
            development_gate(metrics, True, names)

    def test_audit_summary_separates_baseline_and_component_success(self):
        metrics = {
            "FMRec": {"HR@20": 10.0, "NDCG@20": 4.0},
            "Frozen_window": {"HR@20": 11.0, "NDCG@20": 5.0},
            "Frozen_reference_window": {"HR@20": 11.0, "NDCG@20": 5.2},
        }
        self.assertEqual(
            audit_gate_summary(metrics, True),
            {
                "baseline": True,
                "reference": False,
                "all_required": False,
            },
        )
        self.assertTrue(audit_gate_summary(metrics)["all_required"])
        metrics["Frozen_reference_window"]["NDCG@20"] = 4.5
        self.assertTrue(audit_gate_summary(metrics, True)["all_required"])
        metrics["Frozen_reference_window"]["HR@20"] = 12.0
        self.assertFalse(audit_gate_summary(metrics, True)["all_required"])
        self.assertEqual(
            audit_gate_summary(None, True),
            {
                "baseline": False,
                "reference": None,
                "all_required": False,
            },
        )
        del metrics["Frozen_reference_window"]
        with self.assertRaisesRegex(ValueError, "audit requires"):
            audit_gate_summary(metrics, True)

    def test_frozen_prior_residual_preserves_order_for_global_only_history(
        self,
    ):
        fm = -torch.arange(41.0).unsqueeze(0)
        fm[:, 0] = -torch.inf
        categories = torch.zeros(41, 2)
        categories[1:, 1] = 1
        categories[[1, 2, 3, 21]] = torch.tensor([1.0, 0.0])
        frozen = {
            "fusion_family": "FMRec_NFGCL_fusion",
            "fm_graph_weight": 0.0,
            "window": {
                "window": 4,
                "weight": 0.8,
                "signal": "probability_residual",
            },
        }
        _, residual = frozen_candidate(
            fm,
            fm,
            [[1, 2, 3, 4]],
            categories,
            torch.tensor([0.75, 0.25]),
            frozen,
            30,
        )
        self.assertTrue(
            torch.equal(
                residual.argsort(descending=True), fm.argsort(descending=True)
            )
        )
        frozen["window"]["signal"] = "unknown"
        with self.assertRaisesRegex(ValueError, "window signal"):
            frozen_candidate(
                fm,
                fm,
                [[1, 2, 3, 4]],
                categories,
                torch.tensor([0.75, 0.25]),
                frozen,
                30,
            )

    def test_frozen_confidence_uses_visible_distribution_without_labels(self):
        fm = -torch.arange(25.0).unsqueeze(0)
        fm[:, 0] = -torch.inf
        categories = torch.zeros(25, 2)
        categories[1:, 0] = 1
        frozen = {
            "fusion_family": "FMRec_NFGCL_fusion",
            "fm_graph_weight": 0.0,
            "window": {
                "window": 2,
                "weight": 0.25,
                "signal": "probability",
                "confidence": "prior_tv",
            },
        }
        with patch(
            "verify_window_seed.window_confidence",
            return_value=torch.zeros(1),
        ) as confidence:
            _, candidate = frozen_candidate(
                fm,
                fm,
                [[1, 2]],
                categories,
                torch.tensor([0.5, 0.5]),
                frozen,
                24,
            )
        self.assertTrue(torch.equal(candidate, fm))
        self.assertTrue(
            torch.allclose(
                confidence.call_args.args[0], torch.tensor([[2.5, 0.5]]) / 3
            )
        )
        frozen["window"]["confidence"] = "unknown"
        with self.assertRaisesRegex(ValueError, "confidence mode"):
            frozen_candidate(
                fm,
                fm,
                [[1, 2]],
                categories,
                torch.tensor([0.5, 0.5]),
                frozen,
                24,
            )

    def test_component_gate_preserves_both_ndcg_and_hr_requirements(self):
        metrics = {
            "FMRec": {"HR@20": 15.625, "NDCG@20": 7.8853},
            "Frozen_window": {"HR@20": 17.1875, "NDCG@20": 8.8105},
            "Frozen_reference_window": {
                "HR@20": 17.1875,
                "NDCG@20": 9.1204,
            },
        }
        self.assertTrue(development_gate(metrics))
        self.assertFalse(development_gate(metrics, True))
        metrics["Frozen_window"]["NDCG@20"] = 9.2
        self.assertTrue(development_gate(metrics, True))
        metrics["Frozen_window"]["HR@20"] = 16.40625
        self.assertFalse(development_gate(metrics, True))
        del metrics["Frozen_reference_window"]
        with self.assertRaisesRegex(ValueError, "frozen reference"):
            development_gate(metrics, True)

    def test_all_selected_users_and_holdouts_survive_seed_change(self):
        data = {
            "smap": {i: i for i in range(1, 25)},
            "train": {u: [1, 2, 3, 4] for u in (8, 101, 943)},
            "val": {u: [5] for u in (8, 101, 943)},
            "test": {u: [6] for u in (8, 101, 943)},
        }
        first = crop_data(data, 3, 80, 1997)
        second = crop_data(data, 3, 80, 1998)
        self.assertEqual(first, second)
        self.assertEqual(first, data)

    def test_frozen_weights_ignore_stored_metric_metadata(self):
        fm = -torch.arange(25).float().unsqueeze(0)
        fm[:, 0] = -torch.inf
        graph = torch.zeros_like(fm)
        graph[:, 0] = -torch.inf
        categories = torch.zeros(25, 2)
        categories[1:, 0] = 1
        prior = torch.tensor([0.9, 0.1])
        frozen = {
            "fusion_family": "FMRec_NFGCL_fusion",
            "fm_graph_weight": 0.0,
            "window": {
                "window": 2,
                "weight": 0.0,
                "signal": "probability_lift",
                "validation": {"NDCG@20": 999},
            },
        }
        _, first = frozen_candidate(
            fm, graph, [[1, 2]], categories, prior, frozen, 24
        )
        frozen["window"]["validation"]["NDCG@20"] = -999
        _, second = frozen_candidate(
            fm, graph, [[1, 2]], categories, prior, frozen, 24
        )
        self.assertTrue(torch.equal(first, fm))
        self.assertTrue(torch.equal(first, second))

    def test_seed_workflow_keeps_reference_fixed_and_reuses_completed_audit(
        self,
    ):
        self.run_frozen_workflow("FMRec_NFGCL_fusion")

    def test_adapter_workflow_keeps_pure_fm_head_and_frozen_ablation(self):
        self.run_frozen_workflow("GraphFMRec_NFGCL_fusion")

    def test_hr_floor_workflow_scores_original_checkpoint_control(self):
        self.run_frozen_workflow("GraphFMRec_NFGCL_fusion", hr_floor=True)

    def test_pure_fm_routing_control_recomputes_probabilities_and_prior(self):
        self.run_frozen_workflow("FMRec_NFGCL_fusion", shuffled=True)

    def test_three_control_workflow_scores_and_reports_every_required_seed(
        self,
    ):
        self.run_frozen_workflow(
            "FMRec_NFGCL_fusion", shuffled=True, additional=True
        )

    def run_frozen_workflow(
        self, family, hr_floor=False, shuffled=False, additional=False
    ):
        """Exercise real small CPU training for each supported family."""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            reference = root / "reference"
            (reference / "models").mkdir(parents=True)
            source = root / "data/ml-100k/dataset.pkl"
            source.parent.mkdir(parents=True)
            data = {
                "smap": {i: i for i in range(1, 25)},
                "train": {8: [1, 2, 3], 101: [2, 3, 4]},
                "val": {8: [4], 101: [5]},
                "test": {8: [5], 101: [6]},
            }
            source.write_bytes(pickle.dumps(data))
            source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
            config = json.loads(
                (ROOT / "configs/server_native128.json").read_text()
            )
            config.update(
                hidden_size=8,
                max_len=4,
                num_blocks=2,
                last=1,
                sample_N=2,
                epochs=2,
                min_epochs=1,
                batch_size=4,
            )
            model_args = {
                "data_dir": str(root / "data"),
                "dimension": 8,
                "seed": 1997,
                "device": "cpu",
                "positive_aware": True,
                "batch_size": 4,
                "graph_epochs": 2,
                "graph_lr": 0.001,
                "graph_eps": 0.1,
                "off_rate": 0.01,
                "uniformity": 0.1,
                "categories": 2,
                "pool": 20,
                "adapter_lr": 0.001,
                "hybrid_epochs": 2,
            }
            if hr_floor:
                model_args["adapter_checkpoint_policy"] = "hr_floor"
            (reference / "iteration_protocol.json").write_text(
                json.dumps(
                    {
                        "original_test_used": False,
                        "verification_audit_role": (
                            "training-derived disjoint cohort; not formal test"
                        ),
                        "users": [8, 101],
                        "model_args": model_args,
                    }
                )
            )
            (reference / "models/protocol.json").write_text(
                json.dumps({"source_sha256": source_hash, "fm_config": config})
            )
            frozen = {
                "fusion_family": family,
                "fm_graph_weight": 0.05,
                "enhanced_graph_weight": 0.05,
                "window": {
                    "window": 2,
                    "weight": 0.1,
                    "signal": "probability_lift",
                },
            }
            (reference / "models/selection.json").write_text(
                json.dumps(frozen)
            )
            if family == "GraphFMRec_NFGCL_fusion":
                frozen["window"].update(
                    protected_head=5, preserve_margins=True
                )
                (reference / "candidate_selection.json").write_text(
                    json.dumps(
                        {
                            "selection_frozen": True,
                            "category_source": "latent",
                            "fusion_family": family,
                            "fm_graph_weight": 0.05,
                            "enhanced_graph_weight": 0.05,
                            "best": frozen["window"],
                            "reference_best": dict(
                                frozen["window"],
                                protected_head=5 if hr_floor else 0,
                            ),
                            **(
                                {"reference_adapter_checkpoint": "ndcg_best"}
                                if hr_floor
                                else {}
                            ),
                        }
                    )
                )
            if shuffled:
                (reference / "candidate_selection.json").write_text(
                    json.dumps(
                        {
                            "selection_frozen": True,
                            "category_source": "latent",
                            "fusion_family": family,
                            "fm_graph_weight": 0.05,
                            "enhanced_graph_weight": 0.05,
                            "best": frozen["window"],
                            "reference_best": dict(frozen["window"]),
                            "reference_category_mode": "shuffle_observed",
                            "reference_category_seed": 17,
                            **(
                                {
                                    "additional_reference_category_seeds": [
                                        18,
                                        19,
                                    ]
                                }
                                if additional
                                else {}
                            ),
                        }
                    )
                )
            args = SimpleNamespace(
                reference_run=reference,
                output=root / "out",
                seed=1998,
                budget_minutes=1,
                threads=1,
                state_file=None,
                require_reference_gate=additional,
            )
            with (
                patch("verify_window_seed.better", return_value=True),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                execute(args)
            saved = json.loads(
                (args.output / "verification_result.json").read_text()
            )
            self.assertEqual(saved["protocol"]["fixed_graph_weight"], 0.05)
            self.assertEqual(
                saved["protocol"]["fixed_window"], frozen["window"]
            )
            self.assertFalse(saved["hyperparameters_reselected"])
            self.assertFalse(saved["original_test_evaluated"])
            self.assertEqual(
                saved["protocol"]["audit_role"],
                "training-derived disjoint cohort; not formal test",
            )
            self.assertEqual(saved["protocol"]["fixed_family"], family)
            if hr_floor:
                self.assertEqual(
                    saved["protocol"]["reference_adapter_checkpoint"],
                    "ndcg_best",
                )
                self.assertIn("NDCG_only_GraphFMRec", saved["development"])
                self.assertIn("Zero_gate_window", saved["audit"])
                self.assertIsNotNone(
                    saved["development_rank_changes_vs_zero_gate"]
                )
            if shuffled:
                self.assertFalse(saved["protocol"]["adapter_trained"])
                self.assertFalse((args.output / "graph_fm").exists())
                self.assertEqual(
                    saved["protocol"]["reference_category_seed"], 17
                )
                category = torch.load(
                    args.output / "categories.pt", weights_only=False
                )
                cached = torch.load(
                    args.output / "development_scores.pt", weights_only=False
                )
                probabilities = window_probabilities(
                    [data["train"][u] for u in sorted(data["train"])],
                    category["reference_categories"],
                    2,
                    category["reference_prior"],
                )
                reranked = window_rerank(
                    cached["fusion"],
                    probabilities,
                    category["reference_categories"],
                    0.1,
                    20,
                    prior=category["reference_prior"],
                )
                self.assertEqual(
                    metric(reranked, cached["labels"]),
                    saved["development"]["Frozen_reference_window"],
                )
                if additional:
                    names = [
                        "Shuffled_window_seed_18",
                        "Shuffled_window_seed_19",
                    ]
                    self.assertEqual(
                        saved["protocol"][
                            "additional_reference_category_seeds"
                        ],
                        [18, 19],
                    )
                    self.assertEqual(
                        set(saved["audit_additional_reference_passed"]),
                        set(names),
                    )
                    for name in names:
                        self.assertIn(name, saved["development"])
                        self.assertIn(name, saved["audit"])
                        self.assertIn(
                            "rank_changes_vs_" + name, saved["audit"]
                        )
                        self.assertTrue(
                            saved["audit_additional_reference_passed"][name]
                        )
            if family == "GraphFMRec_NFGCL_fusion":
                self.assertTrue(saved["protocol"]["adapter_trained"])
                self.assertIn("Frozen_reference_window", saved["audit"])
                for split in (saved["development"], saved["audit"]):
                    self.assertEqual(
                        split["FMRec"]["NDCG@5"],
                        split["Frozen_window"]["NDCG@5"],
                    )
                accounted = sum(
                    row["seconds"]
                    for stage in ("baseline", "nfgcl", "graph_fm")
                    for row in json.loads(
                        (args.output / stage / "history.json").read_text()
                    )
                )
                self.assertAlmostEqual(accounted, saved["training_seconds"])
            audit_hash = hashlib.sha256(
                (args.output / "audit_scores.pt").read_bytes()
            ).hexdigest()
            with contextlib.redirect_stdout(io.StringIO()):
                execute(args)
            self.assertEqual(
                hashlib.sha256(
                    (args.output / "audit_scores.pt").read_bytes()
                ).hexdigest(),
                audit_hash,
            )
            self.assertEqual(
                hashlib.sha256(source.read_bytes()).hexdigest(), source_hash
            )

    def test_adapter_family_anchors_pure_fmrec_not_adapter_scores(self):
        fm = -torch.arange(41.0).unsqueeze(0)
        fm[:, 0] = -torch.inf
        adapted = fm.clone()
        adapted[:, 21] = 100
        categories = torch.zeros(41, 2)
        categories[1:, 0] = 1
        frozen = {
            "fusion_family": "GraphFMRec_NFGCL_fusion",
            "fm_graph_weight": 1.0,
            "enhanced_graph_weight": 0.0,
            "window": {
                "window": 2,
                "weight": 0.0,
                "signal": "probability",
                "protected_head": 5,
            },
        }
        with self.assertRaises(ValueError):
            frozen_candidate(
                fm,
                fm,
                [[1, 2]],
                categories,
                torch.tensor([1.0, 0.0]),
                frozen,
                40,
            )
        fused, candidate = frozen_candidate(
            fm,
            fm,
            [[1, 2]],
            categories,
            torch.tensor([1.0, 0.0]),
            frozen,
            40,
            adapted=adapted,
        )
        self.assertTrue(torch.equal(fused, adapted))
        self.assertEqual(
            candidate.argsort(descending=True)[0, :6].tolist(),
            [1, 2, 3, 4, 5, 21],
        )
