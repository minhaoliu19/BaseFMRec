"""Training-only split and source-identity genre probabilities."""

import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from src.data.splits import training_development_split  # noqa: E402
from src.interest.categories import movie_genre_categories  # noqa: E402
from src.interest.window import window_probabilities  # noqa: E402


class SemanticWindowTests(unittest.TestCase):
    """Protect chronology, source IDs and multi-label probability mass."""

    def test_development_split_uses_only_training_events(self):
        original = {u: [1, 2, 3, 4, 5, 6] for u in range(4)}
        smap = {i: i for i in range(1, 10)}
        result = training_development_split(original, smap, 3, 5)
        self.assertEqual(len(result["train"]), 3)
        for user in result["train"]:
            self.assertEqual(result["train"][user], [2, 3, 4])
            self.assertEqual(result["val"][user], [5])
            self.assertEqual(result["test"][user], [6])
        self.assertEqual(original[0], [1, 2, 3, 4, 5, 6])
        self.assertEqual(result["smap"], smap)
        with self.assertRaises(ValueError):
            training_development_split({0: [1, 2, 3]}, smap)

    def test_genres_match_source_ids_and_normalize_multilabel_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "metadata.zip"
            with zipfile.ZipFile(path, "w") as archive:
                archive.writestr("ml-100k/u.genre", "A|0\nB|1\nC|2\n")
                archive.writestr(
                    "ml-100k/u.item",
                    "10|Title|||url|1|1|0\n" "30|Other|||url|0|0|1\n",
                )
            categories, names = movie_genre_categories(path, {30: 1, 10: 2})
            self.assertEqual(names, ["A", "B", "C"])
            self.assertTrue(
                torch.equal(categories[1], torch.tensor([0.0, 0.0, 1.0]))
            )
            self.assertTrue(
                torch.equal(categories[2], torch.tensor([0.5, 0.5, 0.0]))
            )
            self.assertTrue(torch.equal(categories[0], torch.zeros(3)))
            prior = torch.ones(3) / 3
            probability = window_probabilities(
                [[2, 1, 2]], categories, 2, prior
            )
            self.assertTrue(torch.allclose(probability.sum(1), torch.ones(1)))
            with self.assertRaises(ValueError):
                movie_genre_categories(path, {99: 1})
