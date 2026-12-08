"""Verify streamed score parity, full coverage and exact stage resumption."""

import contextlib
import copy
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
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
from server_train import build_model, load_checkpoint, model_args  # noqa: E402
from src.evaluation.ranking import metric  # noqa: E402
from src.evaluation.streaming import (  # noqa: E402
    MetricSums,
    evaluate_family,
    graph_metrics,
    model_score_batches,
)
from src.experiments.server import (  # noqa: E402
    OutputLock,
    build_plan,
    load_data,
    run,
)
from src.experiments.training import fm_scores  # noqa: E402
from src.graph.nfgcl import NFGCL, normalized_graph  # noqa: E402
from src.interest.categories import cluster_categories  # noqa: E402


class ServerExperimentTests(unittest.TestCase):
    """Use real tiny models and synthetic targets, never old test data."""

    def setUp(self):
        torch.set_num_threads(1)
        self.temporary = tempfile.TemporaryDirectory()
        self.folder = Path(self.temporary.name)
        self.addCleanup(self.temporary.cleanup)
        self.data = {
            "smap": {str(i): i for i in range(1, 129)},
            "train": {
                u: [1 + (i + u) % 30 for i in range(10)]
                for u in (7, 23, 45, 89, 101)
            },
            "val": {u: [100 + i] for i, u in enumerate((7, 23, 45, 89, 101))},
            "test": {u: [110 + i] for i, u in enumerate((7, 23, 45, 89, 101))},
        }
        source = self.folder / "data/ml-100k/dataset.pkl"
        source.parent.mkdir(parents=True)
        source.write_bytes(pickle.dumps(self.data))
        fm = json.loads((ROOT / "configs/server_native128.json").read_text())
        fm.update(
            hidden_size=8,
            max_len=4,
            num_blocks=2,
            last=1,
            sample_N=2,
            epochs=2,
            min_epochs=2,
            batch_size=4,
            eval_batch_size=2,
        )
        (self.folder / "fm.json").write_text(json.dumps(fm))
        config = json.loads((ROOT / "configs/server_nfgcl.json").read_text())
        config["fm_config"] = "fm.json"
        config["graph"].update(epochs=2, batch_size=8)
        config["adapter"]["epochs"] = 2
        config["evaluation"]["batch_size"] = 2
        (self.folder / "config.json").write_text(json.dumps(config))
        self.cli = SimpleNamespace(
            config=self.folder / "config.json",
            data_dir=self.folder / "data",
            dataset="ml-100k",
            output=self.folder / "run",
            device="cpu",
            seeds=[1997],
            users=0,
            max_train=0,
            holdout_offset=0,
            selection_seed=1997,
            protocol="original_validation",
            audit_internal=False,
            threads=1,
            epochs=None,
            graph_epochs=None,
            adapter_epochs=None,
            batch_size=None,
            eval_batch_size=None,
            graph_weight=None,
            window_weight=None,
            no_adapter=False,
            budget_minutes=0,
            stop_after_epochs=None,
            resume=False,
            check_only=False,
            smoke=False,
        )
        self.args = model_args(fm, self.data, "baseline", 1997, "cpu")

    def test_full_data_preserves_every_original_training_prefix(self):
        data, _, _, details = load_data(self.cli)
        self.assertEqual(data, self.data)
        self.assertEqual(details["train_examples"], 45)
        self.assertEqual(details["candidate_items"], 128)
        self.assertTrue(details["all_users"])

    def test_training_audit_isolated_and_never_silently_drops_user(self):
        self.cli.protocol = "train_holdout"
        data, _, _, _ = load_data(self.cli)
        for user in data["train"]:
            original = self.data["train"][user]
            self.assertEqual(data["train"][user], original[:-2])
            self.assertEqual(data["val"][user], original[-2:-1])
            self.assertEqual(data["test"][user], original[-1:])
        self.cli.max_train = 3
        with self.assertRaisesRegex(ValueError, "no users were skipped"):
            load_data(self.cli)

    def test_original_test_cannot_be_opened_as_internal_audit(self):
        self.cli.audit_internal = True
        with self.assertRaisesRegex(ValueError, "train_holdout"):
            build_plan(self.cli)

    def test_streamed_models_match_dense_and_restore_rng(self):
        model = build_model(self.args).eval()
        other = copy.deepcopy(model)
        histories = [self.data["train"][u] for u in sorted(self.data["train"])]
        dense = fm_scores(model, histories, self.args)
        torch.manual_seed(421)
        previous = torch.get_rng_state().clone()
        first = model_score_batches(model, self.data, self.args)
        second = model_score_batches(other, self.data, self.args)
        collected, paired = [], []
        for values, labels in first:
            other_values, other_labels = next(second)
            self.assertTrue(torch.equal(labels, other_labels))
            collected.append(values)
            paired.append(other_values)
        second.close()
        self.assertTrue(torch.equal(torch.cat(collected), dense))
        self.assertTrue(torch.equal(torch.cat(paired), dense))
        self.assertTrue(torch.equal(previous, torch.get_rng_state()))

    def test_graph_streaming_matches_full_catalog_without_scores_method(self):
        graph, _, users = normalized_graph(self.data["train"], 128)
        model = NFGCL(graph, len(users), 128, dimension=8)
        labels = torch.tensor([self.data["val"][u][0] for u in users])
        with torch.no_grad():
            expected = metric(model.scores(torch.arange(len(users))), labels)
        with patch.object(model, "scores", side_effect=AssertionError):
            actual = graph_metrics(model, self.data, 2)
        for key in expected:
            self.assertAlmostEqual(actual[key], expected[key], places=5)

    def test_zero_added_weights_preserve_baseline_ranks_for_every_user(self):
        model = build_model(self.args).eval()
        graph_data, _, users = normalized_graph(self.data["train"], 128)
        graph = NFGCL(graph_data, len(users), 128, dimension=8)
        with torch.no_grad():
            items = graph.representations()[0][graph.user_count :]
        counts = torch.ones(129)
        counts[0] = 0
        categories, _ = cluster_categories(items, counts, classes=8)
        selection = {
            "fusion_family": "FMRec_NFGCL_fusion",
            "fm_graph_weight": 0,
            "window": {"window": 10, "weight": 0, "preserve_margins": True},
        }
        result = evaluate_family(
            model,
            None,
            graph,
            self.data,
            self.args,
            selection,
            categories,
            torch.ones(8) / 8,
            100,
            self.folder / "ranks.csv",
        )
        self.assertEqual(result["users"], 5)
        self.assertEqual(
            result["metrics"]["FMRec"],
            result["metrics"]["Frozen_window"],
        )
        self.assertEqual(
            result["rank_changes"]["FMRec"],
            {"targets_entered_top20": 0, "targets_exited_top20": 0},
        )
        self.assertEqual(
            len((self.folder / "ranks.csv").read_text().splitlines()), 6
        )

    def test_output_lock_excludes_concurrent_writer_and_releases(self):
        with OutputLock(self.folder):
            with self.assertRaisesRegex(RuntimeError, "Another process"):
                with OutputLock(self.folder):
                    pass
        with OutputLock(self.folder):
            pass

    def test_resume_matches_all_three_training_trajectories(self):
        self.cli.protocol = "train_holdout"
        self.cli.output = self.folder / "continuous"
        with contextlib.redirect_stdout(io.StringIO()):
            continuous = run(self.cli)
            interrupted = copy.copy(self.cli)
            interrupted.output = self.folder / "resumed"
            interrupted.stop_after_epochs = 1
            for invocation in range(8):
                resumed = run(interrupted)
                if resumed["completed"]:
                    break
                interrupted.resume = True
        self.assertTrue(continuous["completed"])
        self.assertTrue(resumed["completed"])
        self.assertEqual(invocation, 3)
        for stage, key in (
            ("baseline", "model_state_dict"),
            ("nfgcl", "model"),
            ("graph_fm", "model"),
        ):
            a = load_checkpoint(
                self.folder / f"continuous/seed_1997/{stage}/latest.pt"
            )[key]
            b = load_checkpoint(
                self.folder / f"resumed/seed_1997/{stage}/latest.pt"
            )[key]
            self.assertEqual(set(a), set(b))
            for name in a:
                left, right = a[name], b[name]
                if left.is_sparse:
                    left, right = left.to_dense(), right.to_dense()
                self.assertTrue(torch.equal(left, right), (stage, name))
        self.assertEqual(
            continuous["seeds"][0]["validation"]["metrics"],
            resumed["seeds"][0]["validation"]["metrics"],
        )
        interrupted.resume = True
        interrupted.stop_after_epochs = None
        with patch(
            "src.experiments.server.train_one", side_effect=AssertionError
        ):
            with contextlib.redirect_stdout(io.StringIO()):
                completed_again = run(interrupted)
        self.assertTrue(completed_again["completed"])
        interrupted.window_weight = 0.1
        with self.assertRaisesRegex(ValueError, "protocol changed"):
            run(interrupted)

    def test_metrics_weight_partial_batch_by_target_count(self):
        total = MetricSums()
        total.add(torch.tensor([1, 6]))
        total.add(torch.tensor([21]))
        values = total.result()
        self.assertAlmostEqual(values["HR@5"], 100 / 3)
        self.assertAlmostEqual(values["HR@20"], 200 / 3)


if __name__ == "__main__":
    unittest.main()
