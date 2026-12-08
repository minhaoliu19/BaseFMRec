"""CPU regressions for lifecycle semantics and crash-consistent selection."""

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import server_train as baseline_training  # noqa: E402
from server_train import (  # noqa: E402
    ROOT,
    atomic_save,
    load_checkpoint,
    model_args,
    restore_committed_best,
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
    data = dict(
        smap={str(i): i for i in range(1, 33)},
        train={1: [1, 2, 3], 2: [2, 3, 4]},
        val={1: [4], 2: [5]},
        test={1: [5], 2: [6]},
    )
    args = model_args(base, data, "baseline", 11, "cpu")
    return args, {}, data


def metrics(value):

    return {
        key: float(value)
        for key in [
            f"{name}@{k}" for name in ("HR", "NDCG") for k in (5, 10, 20)
        ]
    }


class ServerLogicReviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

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


if __name__ == "__main__":
    unittest.main()
