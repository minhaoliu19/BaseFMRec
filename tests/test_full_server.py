import copy
import json
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from full_sequence_data import (  # noqa: E402
    FullPrefixDataset,
    normalize_item_ids,
)
from server_train import ROOT, model_args  # noqa: E402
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
    data = dict(
        smap={str(i): i for i in range(1, 33)},
        train={1: [1, 2, 3, 4], 2: [2, 3, 4, 5]},
        val={1: [5], 2: [6]},
        test={1: [6], 2: [7]},
    )
    return baseline, {}, data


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


if __name__ == "__main__":
    unittest.main()
