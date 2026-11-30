"""Small deterministic regressions, not a real dataset training experiment."""

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import server_score_fusion as train_score_fusion  # noqa: E402
from fmrec import LayerNorm as InnerNorm  # noqa: E402
from model import LayerNorm as OuterNorm  # noqa: E402
from server_score_fusion import run_pipeline  # noqa: E402
from server_train import (  # noqa: E402
    ROOT,
    build_model,
    check_optimizer_state,
    load_checkpoint,
    model_args,
    save_numerical_failure,
)


class NumericalUpdateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_native_and_manual_layernorm_math_and_gradients_agree(self):
        for cls in (OuterNorm, InnerNorm):
            manual = cls(8).double()
            native = cls(8).double()
            native.load_state_dict(manual.state_dict())
            native.impl = "native"
            x = torch.randn(2, 3, 8, dtype=torch.float64, requires_grad=True)
            y = x.detach().clone().requires_grad_()
            g = torch.randn_like(x)
            a = manual(x)
            b = native(y)
            ga = torch.autograd.grad(a, (x, manual.weight, manual.bias), g)
            gb = torch.autograd.grad(b, (y, native.weight, native.bias), g)
            torch.testing.assert_close(a, b, rtol=1e-10, atol=1e-10)
            for u, v in zip(ga, gb):
                torch.testing.assert_close(u, v, rtol=1e-10, atol=1e-10)

    def test_legacy_args_keep_manual_and_new_config_uses_native(self):
        cfg = json.loads((ROOT / "configs/server_native128.json").read_text())
        cfg.update(hidden_size=4, max_len=3, num_blocks=2, last=1)
        data = dict(
            smap={str(i): i for i in range(1, 33)},
            train={1: [1, 2, 3]},
            val={1: [4]},
            test={1: [5]},
        )
        args = model_args(cfg, data, "baseline", 1, "cpu")
        native = build_model(args)
        self.assertTrue(
            all(
                m.impl == "native"
                for m in native.modules()
                if isinstance(m, (OuterNorm, InnerNorm))
            )
        )
        delattr(args, "layer_norm_impl")
        legacy = build_model(args)
        self.assertTrue(
            all(
                m.impl == "manual"
                for m in legacy.modules()
                if isinstance(m, (OuterNorm, InnerNorm))
            )
        )
        self.assertEqual(set(native.state_dict()), set(legacy.state_dict()))

    def test_finite_gradient_can_overflow_adam_state_while_parameter_is_finite(
        self,
    ):
        p = torch.nn.Parameter(torch.ones(1))
        opt = torch.optim.Adam([p], lr=0.001, foreach=False)
        p.grad = torch.tensor([1e30])
        self.assertTrue(torch.isfinite(p.grad).all())
        opt.step()
        self.assertTrue(torch.isfinite(p).all())
        with self.assertRaisesRegex(FloatingPointError, "exp_avg_sq"):
            check_optimizer_state(opt, "After update")

    def test_negative_second_moment_is_rejected(self):
        p = torch.nn.Parameter(torch.ones(1))
        opt = torch.optim.Adam([p], foreach=False)
        p.grad = torch.ones(1)
        opt.step()
        opt.state[p]["exp_avg_sq"].fill_(-1)
        with self.assertRaisesRegex(FloatingPointError, "negative Adam"):
            check_optimizer_state(opt, "Before update")

    def test_failure_snapshot_preserves_state_and_is_marked_diagnostic(self):
        model = torch.nn.Linear(2, 1)
        opt = torch.optim.Adam(model.parameters())
        model(torch.ones(1, 2)).sum().backward()
        args = SimpleNamespace(device="cpu")
        with tempfile.TemporaryDirectory() as folder:
            save_numerical_failure(
                folder,
                model,
                opt,
                (torch.tensor([[1]]), torch.tensor([[2]])),
                args,
                dict(epoch=1, batch=2, phase="optimizer_state_after_update"),
                FloatingPointError("test overflow"),
            )
            saved = load_checkpoint(
                Path(folder) / "numerical_failure_snapshot.pt"
            )
            self.assertIn("never resume", saved["record"]["note"])
            self.assertIn("weight", saved["gradients"])
            self.assertEqual(saved["record"]["details"]["batch"], 2)

    def test_cpu_backend_reaches_head_and_records_native_model_mode(self):
        cfg = json.loads((ROOT / "configs/server_native128.json").read_text())
        cfg.update(
            hidden_size=4,
            max_len=3,
            num_blocks=2,
            last=1,
            sample_N=2,
            batch_size=2,
            eval_batch_size=2,
            epochs=1,
            min_epochs=1,
        )
        head = json.loads(
            (ROOT / "configs/score_fusion_server.json").read_text()
        )
        head.update(
            epochs=1, batch_size=2, num_interests=2, alpha_grid=[0.0, 0.2]
        )
        data = dict(
            smap={str(i): i for i in range(1, 33)},
            train={1: [1, 2, 3], 2: [2, 3, 4]},
            val={1: [4], 2: [5]},
            test={1: [5], 2: [6]},
        )
        with (
            tempfile.TemporaryDirectory() as folder,
            contextlib.redirect_stdout(io.StringIO()),
            patch.object(
                train_score_fusion, "CPUAdam", wraps=train_score_fusion.CPUAdam
            ) as factory,
        ):
            result = run_pipeline(
                data, cfg, head, folder, [1], "cpu", backend="cpu", threads=1
            )
            self.assertTrue(result["completed"])
            self.assertEqual(factory.call_count, 1)
            saved = load_checkpoint(Path(folder) / "seed_1/baseline/best.pt")
            self.assertEqual(saved["args"]["optimizer_backend"], "cpu")
            self.assertEqual(saved["args"]["layer_norm_impl"], "native")


if __name__ == "__main__":
    unittest.main()
