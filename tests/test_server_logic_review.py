"""CPU regressions for lifecycle semantics and crash-consistent selection."""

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
import server_score_fusion as head_training  # noqa: E402
import server_train as baseline_training  # noqa: E402
from score_fusion import (  # noqa: E402
    AdaptiveLifecycle,
    FrozenScoreFusion,
    LifecycleScoreHead,
    head_kwargs,
)
from server_train import (  # noqa: E402
    ROOT,
    atomic_json,
    atomic_save,
    build_model,
    cpu_model_state,
    load_checkpoint,
    model_args,
    restore_committed_best,
    seed_all,
)


def fixture():
    base = json.loads((ROOT / "configs/server_native128.json").read_text())
    base.update(
        hidden_size=4,
        max_len=3,
        num_blocks=2,
        last=1,
        sample_N=2,
        epochs=3,
        min_epochs=3,
        patience=5,
        batch_size=2,
        eval_batch_size=2,
    )
    config = json.loads(
        (ROOT / "configs/score_fusion_server.json").read_text()
    )
    config.update(
        epochs=3,
        patience=5,
        batch_size=2,
        num_interests=2,
        alpha_grid=[0.0, 0.2],
    )
    data = dict(
        smap={str(i): i for i in range(1, 33)},
        train={1: [1, 2, 3], 2: [2, 3, 4]},
        val={1: [4], 2: [5]},
        test={1: [5], 2: [6]},
    )
    args = model_args(base, data, "baseline", 11, "cpu")
    return args, config, data


def fusion_model(args, config):
    baseline = build_model(args)
    seed_all(args.random_seed + 33)
    head = LifecycleScoreHead(args.hidden_size, **head_kwargs(config))
    seed_all(args.random_seed)
    return FrozenScoreFusion(baseline, head, config["confidence_gate"])


def replay(module, trace):
    assignment = F.one_hot(torch.tensor([trace]), 2).float()
    return module.state_from_assignments(
        assignment, torch.ones(assignment.shape[:2], dtype=torch.bool)
    )[1]


def metrics(value):
    return {key: float(value) for key in head_training.METRICS}


class ServerLogicReviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_raw_activity_survives_capped_burst_without_inventing_evidence(
        self,
    ):
        module = AdaptiveLifecycle(4, 2, options=dict(activity_source="raw"))
        stats = replay(module, [0] * 200)
        self.assertEqual(int(stats["states"][0, 0]), 1)
        self.assertLess(float(stats["effective_counts"][0, 0]), 4.0)
        self.assertTrue(
            torch.equal(stats["event_weights"][0, 4:, 0], torch.zeros(196))
        )
        self.assertGreater(float(stats["activity"][0, 0]), 0.95)
        absent = replay(module, [0] * 200 + [1] * 100)
        self.assertLess(float(absent["activity"][0, 0]), 0.01)

    def test_active_mature_interest_does_not_demote_during_continuous_visits(
        self,
    ):
        options = dict(
            activity_source="raw",
            activity_horizon=5.0,
            activity_scale=0.8,
            activity_up=[0.1, 0.15, 0.2],
            burst_reset_gap=1,
            fresh_bursts=[1, 1, 1],
            min_dwell=1,
        )
        module = AdaptiveLifecycle(4, 2, (1.2, 2.0, 3.0), 2.0, options=options)
        established = ([0] * 3 + [1]) * 20
        before = replay(module, established)
        after = replay(module, established + [0] * 200)
        self.assertEqual(int(before["states"][0, 0]), 4)
        self.assertEqual(int(after["states"][0, 0]), 4)
        self.assertEqual(
            int(before["demotions"][0, 0]), int(after["demotions"][0, 0])
        )

    def test_old_checkpoints_keep_evidence_activity_new_server_config_uses_raw(
        self,
    ):
        legacy = AdaptiveLifecycle(4, 2)
        self.assertEqual(legacy.options["activity_source"], "evidence")
        self.assertLess(
            float(replay(legacy, [0] * 200)["activity"][0, 0]), 0.001
        )
        _, config, _ = fixture()
        self.assertEqual(config["lifecycle_options"]["activity_source"], "raw")
        with self.assertRaises(ValueError):
            AdaptiveLifecycle(4, 2, options=dict(activity_source="unknown"))

    def test_best_snapshot_does_not_follow_live_parameter_updates(self):
        model = torch.nn.Linear(2, 1)
        snapshot = cpu_model_state(model)
        expected = snapshot["weight"].clone()
        with torch.no_grad():
            model.weight.add_(5.0)
        torch.testing.assert_close(
            snapshot["weight"], expected, rtol=0, atol=0
        )

    def test_latest_can_recover_missing_best_and_reject_legacy_future_best(
        self,
    ):
        committed = dict(
            epoch=1, signature="protocol", validation=metrics(1.0)
        )
        with tempfile.TemporaryDirectory() as folder:
            latest = dict(next_epoch=1, best_checkpoint=committed)
            restored = restore_committed_best(folder, latest, "protocol")
            self.assertEqual(restored, committed)
            self.assertEqual(
                load_checkpoint(Path(folder) / "best.pt"), committed
            )
            atomic_save(Path(folder) / "best.pt", dict(committed, epoch=2))
            with self.assertRaisesRegex(ValueError, "ahead"):
                restore_committed_best(folder, dict(next_epoch=1), "protocol")

    def test_baseline_crash_between_best_and_latest_rolls_back_selection(self):
        args, _, data = fixture()
        real_save = baseline_training.atomic_save

        def interrupt(path, value):
            if Path(path).name == "latest.pt" and value["next_epoch"] == 2:
                raise OSError("simulated interruption before latest commit")
            return real_save(path, value)

        with (
            tempfile.TemporaryDirectory() as folder,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            root = Path(folder)
            with (
                patch.object(
                    baseline_training,
                    "evaluate",
                    side_effect=[metrics(1), metrics(2)],
                ),
                patch.object(
                    baseline_training, "atomic_save", side_effect=interrupt
                ),
            ):
                with self.assertRaisesRegex(OSError, "simulated interruption"):
                    baseline_training.train_one(
                        data, args, root, "torch", "protocol"
                    )
            self.assertEqual(load_checkpoint(root / "best.pt")["epoch"], 2)
            self.assertEqual(
                load_checkpoint(root / "latest.pt")["next_epoch"], 1
            )
            (root / "history.json").unlink()
            original_update = baseline_training.update
            checks = []

            def checked_update(*positional, **keywords):
                checks.append(load_checkpoint(root / "best.pt")["epoch"])
                self.assertEqual(
                    len(json.loads((root / "history.json").read_text())), 1
                )
                return original_update(*positional, **keywords)

            with (
                patch.object(
                    baseline_training, "evaluate", return_value=metrics(0.5)
                ),
                patch.object(
                    baseline_training, "update", side_effect=checked_update
                ),
            ):
                result = baseline_training.train_one(
                    data, args, root, "torch", "protocol", stop_after=1
                )
            self.assertTrue(checks)
            self.assertEqual(checks[0], 1)
            self.assertEqual(result["best_epoch"], 1)
            self.assertEqual(
                load_checkpoint(root / "latest.pt")["best_checkpoint"][
                    "epoch"
                ],
                1,
            )

    def test_head_crash_between_best_and_latest_rolls_back_selection(self):
        args, config, data = fixture()
        real_save = head_training.atomic_save

        def interrupt(path, value):
            if Path(path).name == "latest.pt" and value["next_epoch"] == 2:
                raise OSError("simulated interruption before latest commit")
            return real_save(path, value)

        def grid(score):
            return {"0.0": metrics(0.0), "0.2": metrics(score)}

        with (
            tempfile.TemporaryDirectory() as folder,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            root = Path(folder)
            model = fusion_model(args, config)
            with (
                patch.object(
                    head_training,
                    "evaluate_grid",
                    side_effect=[{"0.0": metrics(0.0)}, grid(1.0), grid(2.0)],
                ),
                patch.object(
                    head_training, "atomic_save", side_effect=interrupt
                ),
            ):
                with self.assertRaisesRegex(OSError, "simulated interruption"):
                    head_training.run_experiment(
                        model,
                        data,
                        args,
                        config,
                        root,
                        "protocol",
                        root / "baseline.pt",
                    )
            self.assertEqual(load_checkpoint(root / "best.pt")["epoch"], 2)
            self.assertEqual(
                load_checkpoint(root / "latest.pt")["next_epoch"], 1
            )
            (root / "history.json").unlink()
            original_train = head_training.train_epoch
            checks = []

            def checked_train(*positional, **keywords):
                checks.append(load_checkpoint(root / "best.pt")["epoch"])
                self.assertEqual(
                    len(json.loads((root / "history.json").read_text())), 1
                )
                return original_train(*positional, **keywords)

            model = fusion_model(args, config)
            with (
                patch.object(
                    head_training, "evaluate_grid", return_value=grid(0.5)
                ),
                patch.object(
                    head_training, "train_epoch", side_effect=checked_train
                ),
            ):
                result = head_training.run_experiment(
                    model,
                    data,
                    args,
                    config,
                    root,
                    "protocol",
                    root / "baseline.pt",
                    stop_after=1,
                )
            self.assertEqual(checks, [1])
            self.assertEqual(result["best_epoch"], 1)
            self.assertEqual(
                load_checkpoint(root / "latest.pt")["best_checkpoint"][
                    "epoch"
                ],
                1,
            )


if __name__ == "__main__":
    unittest.main()
