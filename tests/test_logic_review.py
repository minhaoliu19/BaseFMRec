"""Boundary regressions from source review. Synthetic CPU tensors only."""

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from score_fusion import (  # noqa: E402
    AdaptiveLifecycle,
    fuse_scores,
    load_frozen_baseline,
)
from server_score_fusion import validate_fusion_config  # noqa: E402
from server_train import (  # noqa: E402
    ROOT,
    build_model,
    catalog_signature,
    model_args,
    update,
    validate_config,
)
from stable_optimizer import CPUAdam  # noqa: E402
from utils import TestDataset, TrainDataset, ValDataset  # noqa: E402


class LogicReviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def base(self):
        return json.loads((ROOT / "configs/server_paper128.json").read_text())

    def test_baseline_rejects_nonfinite_and_invalid_loss_settings(self):
        for key, value in [
            ("lr", float("nan")),
            ("Loss_Alpha", float("inf")),
            ("Loss_Beta", -1.0),
            ("num_blocks", 2.5),
            ("last", 1.5),
            ("batch_size", True),
        ]:
            cfg = self.base()
            cfg[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_config(cfg)

    def test_adaptive_rejects_nonfinite_direct_parameters(self):
        for options in [
            dict(burst_cap=float("nan")),
            dict(burst_power=float("inf")),
        ]:
            with self.assertRaises(ValueError):
                AdaptiveLifecycle(4, options=options)
        with self.assertRaises(ValueError):
            AdaptiveLifecycle(4, temperature=float("nan"))

    def test_optional_version_and_options_work_consistently(self):
        cfg = json.loads(
            (ROOT / "configs/score_fusion_server.json").read_text()
        )
        cfg.pop("lifecycle_version")
        cfg.pop("lifecycle_options")
        validate_fusion_config(cfg)

    def test_linear_flow_derivatives_match_finite_differences(self):
        cfg = self.base()
        cfg.update(hidden_size=4, max_len=3, num_blocks=2, last=1)
        data = dict(
            smap={str(i): i for i in range(1, 33)},
            train={1: [1, 2, 3]},
            val={1: [4]},
            test={1: [5]},
        )
        fm = build_model(model_args(cfg, data, "baseline", 1, "cpu")).fm
        t = torch.tensor([0.2, 0.6], dtype=torch.float64)
        delta = 1e-5
        for f, derivative in [
            (fm.a_t_fn, fm.a_t_derivative),
            (fm.b_t_fn, fm.b_t_derivative),
        ]:
            torch.testing.assert_close(
                (f(t + delta) - f(t - delta)) / (2 * delta), derivative(t)
            )

    def test_catalog_fingerprint_checks_identity_not_only_size(self):
        cfg = self.base()
        cfg.update(hidden_size=4, max_len=3, num_blocks=2, last=1)
        data = dict(
            smap={str(i): i for i in range(1, 33)},
            train={1: [1, 2, 3]},
            val={1: [4]},
            test={1: [5]},
        )
        reordered = dict(data, smap=dict(reversed(list(data["smap"].items()))))
        self.assertEqual(catalog_signature(data), catalog_signature(reordered))
        bad = copy.deepcopy(data)
        bad["smap"]["1"], bad["smap"]["2"] = 2, 1
        args = model_args(cfg, data, "baseline", 1, "cpu")
        model = build_model(args)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "base.pt"
            torch.save(
                dict(args=vars(args), model_state_dict=model.state_dict()),
                path,
            )
            with self.assertRaisesRegex(ValueError, "mapping"):
                load_frozen_baseline(path, "cpu", bad, "ml-100k")

    def test_numpy_histories_preserve_concatenation_and_target_isolation(self):
        train = {1: np.array([1, 2, 3])}
        val = {1: np.array([4])}
        test = {1: np.array([5])}
        sample = TestDataset(train, val, test, 5, True)[0]
        self.assertEqual(sample[0].tolist(), [0, 1, 2, 3, 4])
        self.assertEqual(sample[2].tolist(), [1, 2, 3, 4])
        self.assertEqual(
            ValDataset(train, val, 5)[0][0].tolist(), [0, 0, 1, 2, 3]
        )
        self.assertEqual(
            TrainDataset({0: np.array([1, 2, 3])}, 4)[0][0].tolist(),
            [0, 0, 1, 2],
        )

    def test_cpu_optimizer_never_partially_copies_nonfinite_weights(self):
        a = torch.nn.Parameter(torch.ones(1))
        b = torch.nn.Parameter(torch.ones(1))
        optimizer = CPUAdam([a, b])
        a.grad = b.grad = torch.ones(1)

        def corrupt(_self):
            with torch.no_grad():
                optimizer.cpu_parameters[0].fill_(9.0)
                optimizer.cpu_parameters[1].fill_(float("inf"))

        with patch.object(torch.optim.Adam, "step", corrupt):
            with self.assertRaises(FloatingPointError):
                optimizer.step()
        torch.testing.assert_close(a, torch.ones(1))
        torch.testing.assert_close(b, torch.ones(1))

    def test_calibration_overflow_is_rejected(self):
        x = torch.tensor([[0.0, 3.3e38, 3.3e38, 3.3e38]])
        with self.assertRaises(FloatingPointError):
            fuse_scores(x, torch.ones_like(x), 0.5)

    def test_bad_loss_component_is_named_before_backward_or_update(self):
        from types import SimpleNamespace

        class BadModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.value = torch.nn.Parameter(torch.ones(1))

            def forward(self, *args, **kwargs):
                return (
                    self.value.sum() * float("nan"),
                    self.value,
                    None,
                    None,
                    self.value.sum(),
                    None,
                )

            def loss_fm_ce(self, *args):
                return self.value.sum()

        model = BadModel()
        opt = torch.optim.SGD(model.parameters(), lr=0.1)
        with self.assertRaisesRegex(
            FloatingPointError, "history_reconstruction"
        ):
            update(
                model,
                (
                    torch.ones(1, 1, dtype=torch.long),
                    torch.ones(1, 1, dtype=torch.long),
                ),
                opt,
                SimpleNamespace(device="cpu", Loss_Alpha=0.2, Loss_Beta=0.4),
            )
        self.assertIsNone(model.value.grad)
        self.assertEqual(float(model.value), 1.0)


if __name__ == "__main__":
    unittest.main()
