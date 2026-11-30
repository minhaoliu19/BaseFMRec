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

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from full_sequence_data import (  # noqa: E402
    FullPrefixDataset,
    normalize_item_ids,
)
from score_fusion import load_frozen_baseline  # noqa: E402
from server_score_fusion import (  # noqa: E402
    audit_dataset,
    main,
    run_pipeline,
    verify_epoch_coverage,
)
from server_train import (  # noqa: E402
    ROOT,
    build_model,
    load_checkpoint,
    model_args,
)
from utils import Data_Train, TrainDataset  # noqa: E402


def fixture():
    baseline = json.loads((ROOT / "configs/server_paper128.json").read_text())
    baseline.update(
        hidden_size=8,
        max_len=3,
        sample_N=2,
        batch_size=2,
        eval_batch_size=2,
        epochs=2,
        min_epochs=2,
        patience=5,
    )
    fusion = json.loads(
        (ROOT / "configs/score_fusion_server.json").read_text()
    )
    fusion.update(
        epochs=2,
        patience=5,
        batch_size=2,
        num_interests=2,
        alpha_grid=[0.0, 0.2],
    )
    data = dict(
        smap={str(i): i for i in range(1, 33)},
        train={1: [1, 2, 3, 4], 2: [2, 3, 4, 5]},
        val={1: [5], 2: [6]},
        test={1: [6], 2: [7]},
    )
    return baseline, fusion, data


class FullServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_lazy_prefixes_are_identical_to_original_exhaustive_expansion(
        self,
    ):
        baseline, _, data = fixture()
        args = model_args(baseline, data, "baseline", 1, "cpu")
        expanded = Data_Train(data["train"], args)
        for history in (False, True):
            old = TrainDataset(expanded.id_seq, args.max_len, history)
            new = FullPrefixDataset(data["train"], args.max_len, history)
            self.assertEqual(len(old), len(new))
            for index in range(len(old)):
                for a, b in zip(old[index], new[index]):
                    torch.testing.assert_close(a, b, rtol=0, atol=0)
            self.assertEqual(new[-1][1].tolist(), [5])
            with self.assertRaises(IndexError):
                new[len(new)]

    def test_zero_based_ids_preserve_every_real_interaction_and_source(self):
        data = dict(
            smap={5: 0, 6: 1, 7: 2},
            train={1: [0, 2, 0, 1]},
            val={1: [0]},
            test={1: [2]},
        )
        original = copy.deepcopy(data)
        fixed, metadata = normalize_item_ids(data)
        self.assertEqual(data, original)
        self.assertEqual(fixed["train"][1], [1, 3, 1, 2])
        self.assertEqual(fixed["val"][1], [1])
        self.assertEqual(fixed["test"][1], [3])
        self.assertEqual(fixed["smap"], {5: 1, 6: 2, 7: 3})
        self.assertEqual(metadata["item_id_offset_from_source"], 1)
        self.assertEqual(len(FullPrefixDataset(fixed["train"], 3)), 3)

    def test_normalization_preserves_one_based_data_rejects_mixed_maps(
        self,
    ):
        _, _, data = fixture()
        normalized, metadata = normalize_item_ids(data)
        self.assertIs(normalized, data)
        self.assertEqual(metadata["item_id_offset_from_source"], 0)
        bad = dict(
            smap={0: 0, 1: 2}, train={1: [0, 2]}, val={1: [0]}, test={1: [2]}
        )
        with self.assertRaises(ValueError):
            normalize_item_ids(bad)

    def test_zero_based_dataset_metadata_survives_complete_pipeline(self):
        baseline, fusion, original = fixture()
        raw = dict(
            smap={key: value - 1 for key, value in original["smap"].items()},
            **{
                split: {
                    u: [i - 1 for i in seq]
                    for u, seq in original[split].items()
                }
                for split in ("train", "val", "test")
            },
        )
        normalized, mapping = normalize_item_ids(raw)
        with (
            tempfile.TemporaryDirectory() as folder,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            result = run_pipeline(
                normalized,
                baseline,
                fusion,
                folder,
                [1],
                "cpu",
                threads=1,
                item_id_mapping=mapping,
            )
            self.assertTrue(result["completed"])
            saved = load_checkpoint(Path(folder) / "seed_1/baseline/best.pt")
            self.assertEqual(saved["args"]["item_id_offset_from_source"], 1)

    def test_lazy_index_storage_scales_with_users_not_number_of_prefix_copies(
        self,
    ):
        sequence = list(range(1, 10001))
        dataset = FullPrefixDataset({7: sequence}, max_len=50, history=True)
        self.assertEqual(len(dataset), 9999)
        self.assertEqual(dataset.offsets, [0, 9999])
        self.assertIs(dataset.train[7], sequence)
        self.assertFalse(hasattr(dataset, "id_seq"))
        self.assertEqual(dataset[-1][2].numel(), 9999)

    def test_pipeline_covers_all_prefixes_defers_test_for_all_seeds(
        self,
    ):
        baseline, fusion, data = fixture()
        with (
            tempfile.TemporaryDirectory() as folder,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            result = run_pipeline(
                data,
                baseline,
                fusion,
                folder,
                [1, 2],
                "cpu",
                threads=1,
                evaluate_test=True,
            )
            self.assertTrue(result["completed"])
            root = Path(folder)
            frozen = json.loads(
                (root / "frozen_selection_all_seeds.json").read_text()
            )
            self.assertEqual(len(frozen), 2)
            for seed in (1, 2):
                for stage in ("baseline", "fusion"):
                    coverage = verify_epoch_coverage(
                        root / f"seed_{seed}" / stage, 6
                    )
                    self.assertTrue(coverage["all_epochs_complete"])
                self.assertTrue(
                    (
                        root / f"seed_{seed}/fusion/comparison_test.json"
                    ).exists()
                )
            test_file = root / "seed_1/fusion/comparison_test.json"
            when = test_file.stat().st_mtime_ns
            run_pipeline(
                data,
                baseline,
                fusion,
                folder,
                [1, 2],
                "cpu",
                threads=1,
                evaluate_test=True,
            )
            self.assertEqual(when, test_file.stat().st_mtime_ns)
            changed = copy.deepcopy(data)
            changed["train"][1][0] = 7
            with self.assertRaises(ValueError):
                run_pipeline(
                    changed, baseline, fusion, folder, [1, 2], "cpu", threads=1
                )

    def test_stop_and_resume_matches_uninterrupted_and_does_not_test_early(
        self,
    ):
        baseline, fusion, data = fixture()
        with (
            tempfile.TemporaryDirectory() as folder,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            root = Path(folder)
            partial = run_pipeline(
                data,
                baseline,
                fusion,
                root / "resume",
                [1],
                "cpu",
                threads=1,
                stop_after_epochs=1,
                evaluate_test=True,
            )
            self.assertFalse(partial["completed"])
            self.assertFalse(
                (root / "resume/frozen_selection_all_seeds.json").exists()
            )
            self.assertFalse((root / "resume/comparison_test.json").exists())
            run_pipeline(
                data, baseline, fusion, root / "resume", [1], "cpu", threads=1
            )
            run_pipeline(
                data, baseline, fusion, root / "full", [1], "cpu", threads=1
            )
            for stage, key in [
                ("baseline", "model_state_dict"),
                ("fusion", "head_state_dict"),
            ]:
                a = load_checkpoint(root / f"resume/seed_1/{stage}/latest.pt")[
                    key
                ]
                b = load_checkpoint(root / f"full/seed_1/{stage}/latest.pt")[
                    key
                ]
                for name in a:
                    torch.testing.assert_close(
                        a[name], b[name], rtol=0, atol=0
                    )

    def test_ml100k_rejects_subset_and_cli_has_no_subset_options(
        self,
    ):
        _, _, data = fixture()
        with self.assertRaises(ValueError):
            audit_dataset(data, "ml-100k", require_reference=True)
        with (
            patch.object(
                sys,
                "argv",
                [
                    "server_score_fusion.py",
                    "--output",
                    "unused",
                    "--max_users",
                    "50",
                ],
            ),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            with self.assertRaises(SystemExit):
                main()

    def test_formal_baseline_loader_rejects_previous_subset_checkpoint(self):
        baseline, _, data = fixture()
        args = model_args(baseline, data, "baseline", 1, "cpu")
        model = build_model(args)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "best.pt"
            bad = dict(vars(args), user_num=151)
            torch.save(
                dict(args=bad, model_state_dict=model.state_dict()), path
            )
            with self.assertRaises(ValueError):
                load_frozen_baseline(
                    path, "cpu", data, "ml-100k", require_full_data=True
                )


if __name__ == "__main__":
    unittest.main()
