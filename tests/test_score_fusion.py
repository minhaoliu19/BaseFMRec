import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from score_fusion import (  # noqa: E402
    FrozenScoreFusion,
    LifecycleScoreHead,
    fuse_scores,
    head_kwargs,
    load_frozen_baseline,
    load_score_fusion,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from predict_score_fusion import recommend  # noqa: E402
from server_score_fusion import (  # noqa: E402
    evaluate_grid,
    make_loaders,
    run_experiment,
    validate_fusion_config,
)
from server_train import (  # noqa: E402
    ROOT,
    build_model,
    eval_loader,
    evaluate,
    load_checkpoint,
    model_args,
    seed_all,
    shared_hash,
)
from utils import TestDataset, TrainDataset, ValDataset  # noqa: E402


def fixture():
    base_config = json.loads(
        (ROOT / "configs/server_paper128.json").read_text()
    )
    base_config.update(
        hidden_size=8, max_len=3, batch_size=2, eval_batch_size=2, sample_N=2
    )
    data = dict(
        smap={str(i): i for i in range(1, 33)},
        train={1: [1, 2, 3, 4], 2: [2, 3, 4, 5]},
        val={1: [5], 2: [6]},
        test={1: [6], 2: [7]},
    )
    config = json.loads(
        (ROOT / "configs/score_fusion_server.json").read_text()
    )
    config.update(
        epochs=3,
        patience=10,
        batch_size=2,
        num_interests=2,
        alpha_grid=[0.0, 0.1, 0.3],
        candidate_chunk=11,
    )
    return base_config, data, config


def make_model(base_config, data, config):
    args = model_args(base_config, data, "baseline", 1997, "cpu")
    baseline = build_model(args)
    seed_all(2030)
    head = LifecycleScoreHead(args.hidden_size, **head_kwargs(config))
    model = FrozenScoreFusion(baseline, head, config["confidence_gate"])
    seed_all(1997)
    return model, args


class ScoreFusionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_zero_alpha_is_exact_baseline_and_zero_confidence_is_safe(self):
        base = torch.tensor([[20.0, 4.0, 1.0, -2.0], [99.0, -1.0, -2.0, -3.0]])
        life = torch.tensor([[8.0, 0.0, 9.0, 1.0], [-20.0, -1.0, 2.0, 3.0]])
        a = fuse_scores(base, life, 0.0)
        b = fuse_scores(base, life, 0.5, torch.zeros(2, 1))
        torch.testing.assert_close(a[:, 1:], base[:, 1:], rtol=0, atol=0)
        torch.testing.assert_close(b[:, 1:], base[:, 1:], rtol=0, atol=0)
        self.assertTrue(torch.isneginf(a[:, 0]).all())
        self.assertTrue(
            torch.isfinite(
                fuse_scores(torch.ones_like(base), torch.ones_like(life), 0.5)[
                    :, 1:
                ]
            ).all()
        )

    def test_alpha_one_can_change_candidates_outside_original_top_positions(
        self,
    ):
        base = torch.tensor([[100.0, 3.0, 2.0, 1.0]])
        life = torch.tensor([[100.0, 0.0, 1.0, 5.0]])
        self.assertEqual(fuse_scores(base, life, 0.0).argmax(-1).item(), 1)
        self.assertEqual(fuse_scores(base, life, 1.0).argmax(-1).item(), 3)

    def test_invalid_or_nonfinite_scores_fail_instead_of_replacement(self):
        scores = torch.randn(2, 33)
        with self.assertRaises(ValueError):
            fuse_scores(scores, scores, -0.1)
        with self.assertRaises(ValueError):
            fuse_scores(scores, scores, 0.2, torch.ones(2))
        broken = scores.clone()
        broken[0, 2] = float("nan")
        with self.assertRaises(FloatingPointError):
            fuse_scores(scores, broken, 0.2)

    def test_head_gradients_exist_and_all_baseline_weights_remain_frozen(self):
        base_config, data, config = fixture()
        model, args = make_model(base_config, data, config)
        before = shared_hash(model.baseline)
        model.train()
        self.assertFalse(model.baseline.training)
        self.assertTrue(
            all(not p.requires_grad for p in model.baseline.parameters())
        )
        train, _ = make_loaders(data, args, config)
        tokens, labels, history = next(iter(train))
        optimizer = torch.optim.Adam(
            [p for p in model.head.parameters() if p.requires_grad], lr=0.01
        )
        loss = torch.nn.functional.cross_entropy(
            model(tokens, history, 0.2), labels.squeeze(-1)
        )
        loss.backward()
        self.assertTrue(
            any(
                p.grad is not None and p.grad.abs().sum() > 0
                for p in model.head.parameters()
            )
        )
        self.assertIsNotNone(model.head.lifecycle.raw_promote.grad)
        self.assertTrue(
            all(p.grad is None for p in model.baseline.parameters())
        )
        optimizer.step()
        self.assertEqual(before, shared_hash(model.baseline))

    def test_chunking_and_right_padding_do_not_change_scores(self):
        seed_all(1)
        embedding = torch.randn(33, 8)
        head = LifecycleScoreHead(8, num_interests=2, candidate_chunk=3)
        history = torch.tensor([[1, 2, 1], [2, 3, 0]])
        a, ca = head(history, embedding)
        head.candidate_chunk = 100
        b, cb = head(torch.nn.functional.pad(history, (0, 4)), embedding)
        torch.testing.assert_close(a, b)
        torch.testing.assert_close(ca, cb)
        empty, confidence = head(
            torch.zeros(2, 3, dtype=torch.long), embedding
        )
        self.assertTrue(torch.equal(empty, torch.zeros_like(empty)))
        self.assertTrue(torch.equal(confidence, torch.zeros_like(confidence)))
        with self.assertRaises(ValueError):
            head(torch.tensor([[1, 0, 2]]), embedding)

    def test_target_never_enters_train_val_or_test_history(self):
        train = TrainDataset({0: [1, 2, 3, 4, 5]}, 2, lifecycle=True)[0]
        self.assertEqual(train[0].tolist(), [3, 4])
        self.assertEqual(train[1].tolist(), [5])
        self.assertEqual(train[2].tolist(), [1, 2, 3, 4])
        val = ValDataset({1: [1, 2, 3]}, {1: [4]}, 2, lifecycle=True)[0]
        test = TestDataset(
            {1: [1, 2, 3]}, {1: [4]}, {1: [5]}, 2, lifecycle=True
        )[0]
        self.assertEqual(val[2].tolist(), [1, 2, 3])
        self.assertEqual(test[2].tolist(), [1, 2, 3, 4])

    def test_zero_alpha_metrics_equal_existing_server_baseline_evaluation(
        self,
    ):
        base_config, data, config = fixture()
        model, args = make_model(base_config, data, config)
        _, val = make_loaders(data, args, config)
        new = evaluate_grid(model, val, args, [0.0])["0.0"]
        old = evaluate(model.baseline, eval_loader(data, args, "val"), args)
        self.assertEqual(new, old)

    def test_resume_matches_uninterrupted_and_selection_keeps_baseline_option(
        self,
    ):
        base_config, data, config = fixture()
        with (
            tempfile.TemporaryDirectory() as folder,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            folder = Path(folder)
            model, args = make_model(base_config, data, config)
            full = run_experiment(
                model,
                data,
                args,
                config,
                folder / "full",
                "fixture",
                folder / "baseline.pt",
            )
            model, args = make_model(base_config, data, config)
            partial = run_experiment(
                model,
                data,
                args,
                config,
                folder / "resume",
                "fixture",
                folder / "baseline.pt",
                stop_after=1,
            )
            self.assertFalse(partial["completed"])
            model, args = make_model(base_config, data, config)
            resumed = run_experiment(
                model,
                data,
                args,
                config,
                folder / "resume",
                "fixture",
                folder / "baseline.pt",
            )
            a, b = [
                load_checkpoint(folder / p / "latest.pt")
                for p in ("full", "resume")
            ]
            for key in a["head_state_dict"]:
                torch.testing.assert_close(
                    a["head_state_dict"][key],
                    b["head_state_dict"][key],
                    rtol=0,
                    atol=0,
                )
            self.assertEqual(
                [r["loss"] for r in a["history"]],
                [r["loss"] for r in b["history"]],
            )
            self.assertEqual(full["selected_alpha"], resumed["selected_alpha"])
            self.assertGreaterEqual(
                full["validation"]["NDCG@20"],
                full["baseline_validation"]["NDCG@20"],
            )
            self.assertTrue(full["baseline_weights_unchanged"])
            self.assertFalse((folder / "full/comparison_test.json").exists())

    def test_checkpoint_loading_rejects_old_condition_injection(self):
        base_config, data, config = fixture()
        model, args = make_model(base_config, data, config)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "baseline.pt"
            torch.save(
                dict(
                    args=vars(args),
                    model_state_dict=model.baseline.state_dict(),
                ),
                path,
            )
            loaded, _, _ = load_frozen_baseline(path, "cpu", data, "ml-100k")
            self.assertEqual(shared_hash(loaded), shared_hash(model.baseline))
            altered = dict(vars(args), interest_lifecycle=1)
            torch.save(
                dict(
                    args=altered, model_state_dict=model.baseline.state_dict()
                ),
                path,
            )
            with self.assertRaises(ValueError):
                load_frozen_baseline(path, "cpu", data, "ml-100k")

    def test_test_runs_only_after_selection_and_is_cached(self):
        base_config, data, config = fixture()
        config.update(epochs=2)
        with (
            tempfile.TemporaryDirectory() as folder,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            folder = Path(folder)
            model, args = make_model(base_config, data, config)
            run_experiment(
                model,
                data,
                args,
                config,
                folder,
                "fixture",
                folder / "baseline.pt",
                stop_after=1,
                evaluate_test=True,
            )
            self.assertFalse((folder / "comparison_test.json").exists())
            self.assertFalse((folder / "frozen_selection.json").exists())
            model, args = make_model(base_config, data, config)
            run_experiment(
                model,
                data,
                args,
                config,
                folder,
                "fixture",
                folder / "baseline.pt",
                evaluate_test=True,
            )
            self.assertTrue((folder / "frozen_selection.json").exists())
            when = (folder / "comparison_test.json").stat().st_mtime_ns
            model, args = make_model(base_config, data, config)
            run_experiment(
                model,
                data,
                args,
                config,
                folder,
                "fixture",
                folder / "baseline.pt",
                evaluate_test=True,
            )
            self.assertEqual(
                when, (folder / "comparison_test.json").stat().st_mtime_ns
            )

    def test_configuration_cannot_disable_baseline_fallback(self):
        _, _, config = fixture()
        validate_fusion_config(config)
        config["alpha_grid"] = [0.1, 0.2]
        with self.assertRaises(ValueError):
            validate_fusion_config(config)

    def test_saved_fusion_loads_for_inference_and_rejects_wrong_backbone(self):
        base_config, data, config = fixture()
        model, args = make_model(base_config, data, config)
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            base = folder / "baseline.pt"
            fusion = folder / "fusion.pt"
            torch.save(
                dict(
                    args=vars(args),
                    model_state_dict=model.baseline.state_dict(),
                ),
                base,
            )
            torch.save(
                dict(
                    head_state_dict=model.head.state_dict(),
                    alpha=0.2,
                    config=config,
                    baseline_checkpoint=str(base),
                    baseline_model_sha256=shared_hash(model.baseline),
                ),
                fusion,
            )
            loaded, loaded_args, saved = load_score_fusion(
                fusion, "cpu", data, "ml-100k"
            )
            seed_all(71)
            a = recommend(model, [1, 2, 3, 4, 5], args.max_len, 0.2, 20, "cpu")
            seed_all(71)
            b = recommend(
                loaded,
                [1, 2, 3, 4, 5],
                loaded_args.max_len,
                saved["alpha"],
                20,
                "cpu",
            )
            self.assertEqual(a, b)
            self.assertEqual(len(b), 20)
            self.assertTrue(all(row["item_id"] != 0 for row in b))
            with torch.no_grad():
                model.baseline.item_embeddings.weight[1, 0] += 1
            torch.save(
                dict(
                    args=vars(args),
                    model_state_dict=model.baseline.state_dict(),
                ),
                base,
            )
            with self.assertRaises(ValueError):
                load_score_fusion(fusion, "cpu", data, "ml-100k")


if __name__ == "__main__":
    unittest.main()
