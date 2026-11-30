import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from score_fusion import (  # noqa: E402
    AdaptiveLifecycle,
    FrozenScoreFusion,
    LifecycleScoreHead,
    head_kwargs,
    load_score_fusion,
)
from server_score_fusion import validate_fusion_config  # noqa: E402
from server_train import (  # noqa: E402
    ROOT,
    build_model,
    model_args,
    seed_all,
    shared_hash,
)


def module(**options):
    return AdaptiveLifecycle(
        4,
        2,
        (1.2, 2.0, 3.0),
        2.0,
        options=dict(
            activity_horizon=5.0,
            activity_scale=0.8,
            activity_up=[0.1, 0.15, 0.2],
            burst_reset_gap=1,
            fresh_bursts=[1, 1, 1],
            min_dwell=1,
            **options,
        ),
    )


def replay(m, trace, padding=0):
    x = F.one_hot(torch.tensor([trace]), m.num_interests).float()
    valid = torch.ones(x.shape[:2], dtype=torch.bool)
    if padding:
        x = F.pad(x, (0, 0, 0, padding))
        valid = F.pad(valid, (0, padding))
    return m.state_from_assignments(x, valid)


class AdaptiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_burst_first_one_decay_exact_zero_and_causal_prefix(self):
        m = module()
        _, s = replay(m, [0] * 10)
        w = s["event_weights"][0, :, 0]
        self.assertEqual(float(w[0]), 1.0)
        self.assertTrue(bool((w[1:5] <= w[:4]).all()))
        self.assertTrue(torch.equal(w[4:], torch.zeros_like(w[4:])))
        _, short = replay(m, [0] * 3)
        torch.testing.assert_close(
            short["event_weights"], s["event_weights"][:, :3]
        )
        self.assertGreater(float(short["event_weights"][0, -1, 0]), 0.0)

    def test_reset_requires_observed_unrelated_gap(self):
        m = AdaptiveLifecycle(4, 2, options=dict(burst_reset_gap=3))
        _, s = replay(m, [0] * 6 + [1, 0])
        self.assertEqual(float(s["event_weights"][0, -1, 0]), 0.0)
        _, s = replay(m, [0] * 6 + [1] * 3 + [0])
        self.assertEqual(float(s["event_weights"][0, -1, 0]), 1.0)

    def test_cap_and_decay_receive_finite_nonzero_gradients(self):
        m = module()
        x = F.one_hot(torch.tensor([[0, 0, 0, 0, 0]]), 2).float()
        effective, _, _, _ = m.burst_evidence(
            x, torch.ones(1, 5, dtype=torch.bool)
        )
        effective.sum().backward()
        for p in (m.raw_burst_cap, m.raw_burst_power):
            self.assertIsNotNone(p.grad)
            self.assertTrue(torch.isfinite(p.grad))
            self.assertNotEqual(float(p.grad), 0.0)

    def test_long_burst_cannot_keep_maturing_forever(self):
        m = AdaptiveLifecycle(4, 2, (4.0, 8.0, 12.0), 3.0, 1.0)
        _, s = replay(m, [0] * 200)
        self.assertEqual(int(s["states"][0, 0]), 1)
        self.assertEqual(float(s["counts"][0, 0]), 200.0)
        self.assertLess(float(s["effective_counts"][0, 0]), 4.0)

    def test_demotes_to_s1_keeps_peak_and_recovery_is_easier(self):
        m = module()
        established = ([0] * 3 + [1]) * 20
        _, s = replay(m, established)
        self.assertEqual(int(s["historical_peak"][0, 0]), 4)
        _, d = replay(m, established + [1] * 80)
        self.assertEqual(int(d["states"][0, 0]), 1)
        self.assertEqual(int(d["historical_peak"][0, 0]), 4)
        _, r = replay(m, established + [1] * 80 + [0])
        _, fresh = replay(m, [0])
        self.assertGreater(int(r["states"][0, 0]), int(fresh["states"][0, 0]))
        self.assertGreater(int(r["recovery_upgrades"][0, 0]), 0)
        self.assertTrue(bool((r["repromote"] < r["promote"]).all()))

    def test_padding_does_not_change_states_activity_or_evidence(self):
        m = module()
        trace = [0, 0, 1, 1, 0, 1, 0]
        _, a = replay(m, trace)
        _, b = replay(m, trace, 11)
        for k in (
            "states",
            "activity",
            "counts",
            "historical_peak",
            "fresh_upgrades",
            "recovery_upgrades",
            "demotions",
        ):
            torch.testing.assert_close(a[k], b[k], rtol=0, atol=0)

    def test_weight_increases_in_both_level_and_activity(self):
        m = module()
        p = F.one_hot(torch.tensor([[1, 4]]), 5).float()
        stats = dict(
            counts=torch.ones(1, 2), activity=torch.tensor([[0.8, 0.8]])
        )
        w, _, _ = m.recommendation_weights(None, None, p, stats)
        self.assertGreater(float(w[0, 1]), float(w[0, 0]))
        p = F.one_hot(torch.tensor([[4, 4]]), 5).float()
        stats["activity"] = torch.tensor([[0.2, 0.8]])
        w, _, _ = m.recommendation_weights(None, None, p, stats)
        self.assertGreater(float(w[0, 1]), float(w[0, 0]))
        self.assertTrue(bool((w <= 1).all()))

    def test_fusion_backward_diagnostics_and_empty_history(self):
        head = LifecycleScoreHead(
            4, num_interests=2, lifecycle_version="adaptive_v2"
        )
        embedding = torch.randn(21, 4)
        scores, c = head(
            torch.tensor([[1, 1, 1, 2, 3, 1], [4, 5, 6, 0, 0, 0]]), embedding
        )
        loss = scores[:, 1:].square().mean() + c.mean()
        loss.backward()
        self.assertTrue(
            all(
                p.grad is None or torch.isfinite(p.grad).all()
                for p in head.parameters()
            )
        )
        for p in (
            head.lifecycle.raw_burst_cap,
            head.lifecycle.raw_burst_power,
            head.lifecycle.raw_activity_horizon,
            head.lifecycle.raw_promote,
        ):
            self.assertIsNotNone(p.grad)
        stats = head.lifecycle.last_stats
        self.assertIn("activity_trace", stats)
        self.assertIn("event_weights", stats)
        self.assertTrue(
            all(
                not v.requires_grad
                for v in stats.values()
                if torch.is_tensor(v)
            )
        )
        empty, confidence = head(
            torch.zeros(2, 4, dtype=torch.long), embedding
        )
        self.assertTrue(torch.equal(empty, torch.zeros_like(empty)))
        self.assertTrue(torch.equal(confidence, torch.zeros_like(confidence)))

    def test_v2_checkpoint_roundtrip_and_version_default(self):
        config = json.loads(
            (ROOT / "configs/score_fusion_server.json").read_text()
        )
        validate_fusion_config(config)
        cfg = json.loads((ROOT / "configs/server_paper128.json").read_text())
        cfg.update(hidden_size=4, num_blocks=2, last=1, max_len=3)
        data = dict(
            smap={str(i): i for i in range(1, 33)},
            train={1: [1, 2, 3]},
            val={1: [4]},
            test={1: [5]},
        )
        args = model_args(cfg, data, "baseline", 1, "cpu")
        baseline = build_model(args)
        head = LifecycleScoreHead(4, **head_kwargs(config))
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            base = folder / "base.pt"
            path = folder / "fusion.pt"
            torch.save(
                dict(args=vars(args), model_state_dict=baseline.state_dict()),
                base,
            )
            torch.save(
                dict(
                    head_state_dict=head.state_dict(),
                    alpha=0.2,
                    config=config,
                    baseline_checkpoint=str(base),
                    baseline_model_sha256=shared_hash(baseline),
                ),
                path,
            )
            model, _, _ = load_score_fusion(path, "cpu", data, "ml-100k")
            self.assertEqual(model.head.lifecycle_version, "adaptive_v2")
            for k, v in head.state_dict().items():
                torch.testing.assert_close(v, model.head.state_dict()[k])
        config.pop("lifecycle_version")
        config.pop("lifecycle_options")
        self.assertEqual(
            head_kwargs(config)["lifecycle_version"], "adaptive_v2"
        )


if __name__ == "__main__":
    unittest.main()
