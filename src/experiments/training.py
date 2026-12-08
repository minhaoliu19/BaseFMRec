"""Shared graph and adapter training for the retained window method."""

import hashlib
import json
import math
import time

import torch
from torch.utils.data import DataLoader

from full_sequence_data import full_train_loader
from server_train import (
    atomic_json,
    atomic_save,
    cpu_model_state,
    finite_or_raise,
    load_checkpoint,
    restore_rng,
    rng_state,
    seed_all,
)
from src.adapter.graph_fmrec import GraphFMRec
from src.evaluation.ranking import metric
from src.graph.nfgcl import (  # noqa: E402
    NFGCL,
    PositiveAwareNFGCL,
    normalized_graph,
)


def split_history(data, split):
    """Return visible history and isolated targets in sorted user order."""
    users = sorted(data["train"])
    histories = [
        list(data["train"][u])
        + (list(data["val"][u]) if split == "test" else [])
        for u in users
    ]
    labels = torch.tensor([data[split][u][0] for u in users])
    return histories, labels


def fm_scores(model, histories, args):
    """Collect paired FM predictions with a fixed evaluation random stream."""
    previous = rng_state()
    was_training = model.training
    try:
        seed_all(args.random_seed + 10000)
        model.eval()
        parts = []
        recent = [history[-args.max_len :] for history in histories]
        padded = torch.tensor(
            [
                [0] * (args.max_len - len(history)) + history
                for history in recent
            ],
            dtype=torch.long,
        )
        # DataLoader consumes its base-seed random number even when shuffle
        # is disabled. Match the protected baseline evaluation random stream.
        loader = DataLoader(
            padded,
            batch_size=args.eval_batch_size,
            shuffle=False,
            num_workers=0,
        )
        with torch.no_grad():
            for batch in loader:
                tokens = batch.to(args.device)
                labels = tokens.new_zeros((len(tokens), 1))
                representation = model(tokens, labels, train_flag=False)[1]
                scores = model.fm_rep_pre(representation)
                finite_or_raise(
                    [("catalog", scores[:, 1:])], "Nonfinite inference"
                )
                scores[:, 0] = -torch.inf
                parts.append(scores.cpu())
        return torch.cat(parts)
    finally:
        model.train(was_training)
        restore_rng(previous)


def train_graph(data, cli, output, deadline, signature):
    """Train original graph objectives, validating once per complete epoch."""
    graph, pairs, users = normalized_graph(data["train"], len(data["smap"]))
    seed_all(cli.seed)
    graph_type = PositiveAwareNFGCL if cli.positive_aware else NFGCL
    model = graph_type(
        graph,
        len(users),
        len(data["smap"]),
        cli.dimension,
        eps=cli.graph_eps,
        off_rate=cli.off_rate,
        gamma=cli.uniformity,
    ).to(cli.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cli.graph_lr)
    loader = DataLoader(pairs, batch_size=cli.batch_size, shuffle=True)
    labels = (
        split_history(data, "val")[1]
        if getattr(cli, "graph_evaluator", None) is None
        else None
    )
    history, best, bad, first, best_saved = [], -math.inf, 0, 0, None
    output.mkdir(parents=True, exist_ok=True)
    latest = output / "latest.pt"
    if latest.exists():
        saved = load_checkpoint(latest)
        if saved["signature"] != signature:
            raise ValueError("Graph checkpoint protocol mismatch")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        history, best_saved = saved["history"], saved["best"]
        best, bad, first = saved["score"], saved["bad"], len(history)
        restore_rng(saved["rng"])
        atomic_save(output / "best.pt", best_saved)
        atomic_json(output / "history.json", history)
    for epoch in range(first, cli.graph_epochs):
        stop_after = getattr(cli, "stop_after_epochs", None)
        if stop_after is not None and epoch - first >= stop_after:
            break
        if epoch and (time.monotonic() >= deadline or bad >= 15):
            break
        started, seen, loss_sum = time.monotonic(), 0, 0.0
        model.train()
        for batch in loader:
            batch = batch.to(cli.device)
            optimizer.zero_grad(set_to_none=True)
            loss = model(batch)
            finite_or_raise([("loss", loss)], "Graph loss")
            loss.backward()
            finite_or_raise(
                [(n, p.grad) for n, p in model.named_parameters()],
                "Graph gradient",
            )
            optimizer.step()
            finite_or_raise(list(model.named_parameters()), "Graph parameter")
            seen += len(batch)
            loss_sum += loss.item() * len(batch)
        if seen != len(pairs):
            raise RuntimeError("Graph epoch omitted training edges")
        evaluator = getattr(cli, "graph_evaluator", None)
        if evaluator is None:
            with torch.no_grad():
                scores = model.scores(
                    torch.arange(len(users), device=cli.device)
                )
            metrics = metric(scores.cpu(), labels)
        else:
            metrics = evaluator(model)
        value = metrics["NDCG@20"]
        if value > best:
            best, bad = value, 0
            best_saved = {
                "model": cpu_model_state(model),
                "epoch": epoch + 1,
                "validation": metrics,
                "signature": signature,
            }
            atomic_save(output / "best.pt", best_saved)
        else:
            bad += 1
        row = {
            "epoch": epoch + 1,
            "loss": loss_sum / seen,
            "seen": seen,
            "validation": metrics,
            "seconds": time.monotonic() - started,
        }
        history.append(row)
        atomic_save(
            latest,
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "history": history,
                "best": best_saved,
                "score": best,
                "bad": bad,
                "signature": signature,
                "rng": rng_state(),
            },
        )
        atomic_json(output / "history.json", history)
        print("NFGCL", json.dumps(row), flush=True)
    model.load_state_dict(best_saved["model"])
    model.eval()
    return model, {
        "epochs": len(history),
        "best_epoch": best_saved["epoch"],
        "validation": best_saved["validation"],
        "training_edges": len(pairs),
    }


def _model_fingerprint(model):
    """Bind an optional HR floor to the exact frozen baseline state."""
    result = hashlib.sha256()
    for name, value in model.state_dict().items():
        result.update(name.encode())
        result.update(str((value.shape, value.dtype)).encode())
        result.update(value.detach().cpu().contiguous().numpy().tobytes())
    return result.hexdigest()


def train_adapter(
    baseline, graph_items, data, args, cli, output, deadline, signature
):
    """Train one trajectory; optionally constrain its checkpoint selection.

    HR-floor selection never changes updates or original NDCG-only early
    stopping. Its zero-gate initialization is an exact baseline fallback.
    The unconstrained control is saved from the same trained trajectory.
    """
    policy = getattr(cli, "adapter_checkpoint_policy", "ndcg")
    if policy not in ("ndcg", "hr_floor"):
        raise ValueError("Unknown adapter checkpoint policy")
    constrained = policy == "hr_floor"
    seed_all(cli.seed + 1)
    model = GraphFMRec(baseline, graph_items.to(args.device)).to(args.device)
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(parameters, lr=cli.adapter_lr)
    loader = full_train_loader(data, args)
    if getattr(cli, "adapter_evaluator", None) is None or constrained:
        histories, labels = split_history(data, "val")
    else:
        histories, labels = None, None
    best, bad, history, best_saved = -math.inf, 0, [], None
    output.mkdir(parents=True, exist_ok=True)
    latest = output / "latest.pt"
    floor, floor_best, baseline_hash, selection_seconds = None, None, None, 0
    if constrained:
        selection_started = time.monotonic()
        baseline_hash = _model_fingerprint(baseline)
        baseline_scores = fm_scores(baseline, histories, args)
        if not torch.equal(baseline_scores, fm_scores(model, histories, args)):
            raise RuntimeError(
                "Zero-gate adapter differs from frozen baseline"
            )
        floor = metric(baseline_scores, labels)
        floor_best = {
            "model": cpu_model_state(model),
            "epoch": 0,
            "validation": floor,
            "signature": signature,
        }
        selection_seconds = time.monotonic() - selection_started
        if not latest.exists():
            atomic_save(output / "best.pt", floor_best)
    if latest.exists():
        saved = load_checkpoint(latest)
        if saved["signature"] != signature:
            raise ValueError("Adapter checkpoint protocol mismatch")
        if saved.get("selection_policy", "ndcg") != policy:
            raise ValueError("Adapter checkpoint selection policy mismatch")
        if constrained:
            if saved["baseline_sha256"] != baseline_hash:
                raise ValueError("Frozen baseline changed since HR-floor run")
            if saved["hr_floor_baseline"] != floor:
                raise ValueError("Frozen baseline validation floor changed")
            floor_best = saved["hr_floor_best"]
            selection_seconds += saved["selection_seconds"]
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        history, best_saved = saved["history"], saved["best"]
        best, bad = saved["score"], saved["bad"]
        if constrained:
            # latest is the completed-epoch commit boundary for both choices.
            atomic_save(output / "best.pt", floor_best)
            atomic_save(output / "ndcg_best.pt", best_saved)
        else:
            atomic_save(output / "best.pt", best_saved)
        atomic_json(output / "history.json", history)
        restore_rng(saved["rng"])
    first = len(history)
    for epoch in range(first, cli.hybrid_epochs):
        stop_after = getattr(cli, "stop_after_epochs", None)
        if stop_after is not None and epoch - first >= stop_after:
            break
        if epoch and (time.monotonic() >= deadline or bad >= 10):
            break
        started, seen, loss_sum = time.monotonic(), 0, 0.0
        model.train()
        for batch in loader:
            tokens, target = [v.to(args.device) for v in batch]
            optimizer.zero_grad(set_to_none=True)
            result = model(tokens, target, train_flag=True)
            loss = (
                result[4]
                + args.Loss_Alpha * model.loss_fm_ce(result[1], target)
                + args.Loss_Beta * result[0]
            )
            finite_or_raise([("loss", loss)], "Adapter loss")
            loss.backward()
            finite_or_raise(
                [(n, p.grad) for n, p in model.named_parameters()],
                "Adapter gradient",
            )
            optimizer.step()
            finite_or_raise(
                list(model.named_parameters()), "Adapter parameter"
            )
            seen += len(target)
            loss_sum += loss.item() * len(target)
        if seen != len(loader.dataset):
            raise RuntimeError("Adapter epoch omitted training prefixes")
        evaluator = getattr(cli, "adapter_evaluator", None)
        if evaluator is None:
            scores = fm_scores(model, histories, args)
            metrics = metric(scores, labels)
        else:
            metrics = evaluator(model)
        if metrics["NDCG@20"] > best:
            best, bad = metrics["NDCG@20"], 0
            best_saved = {
                "model": cpu_model_state(model),
                "epoch": epoch + 1,
                "validation": metrics,
                "signature": signature,
            }
            atomic_save(
                output / ("ndcg_best.pt" if constrained else "best.pt"),
                best_saved,
            )
        else:
            bad += 1
        if (
            constrained
            and metrics["HR@20"] >= floor["HR@20"]
            and metrics["NDCG@20"] > floor_best["validation"]["NDCG@20"]
        ):
            floor_best = {
                "model": cpu_model_state(model),
                "epoch": epoch + 1,
                "validation": metrics,
                "signature": signature,
            }
            atomic_save(output / "best.pt", floor_best)
        row = {
            "epoch": epoch + 1,
            "loss": loss_sum / seen,
            "seen": seen,
            "validation": metrics,
            "gate": model.core.item_embeddings.raw_gate.tanh().item(),
            "seconds": time.monotonic() - started,
        }
        history.append(row)
        checkpoint = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "history": history,
            "best": best_saved,
            "score": best,
            "bad": bad,
            "signature": signature,
            "rng": rng_state(),
        }
        if constrained:
            checkpoint.update(
                selection_policy=policy,
                hr_floor_best=floor_best,
                hr_floor_baseline=floor,
                baseline_sha256=baseline_hash,
                selection_seconds=selection_seconds,
            )
        atomic_save(latest, checkpoint)
        atomic_json(output / "history.json", history)
        print("GRAPH_FM", json.dumps(row), flush=True)
    selected = floor_best if constrained else best_saved
    model.load_state_dict(selected["model"])
    result = {
        "epochs": len(history),
        "best_epoch": selected["epoch"],
        "validation": selected["validation"],
    }
    if constrained:
        result.update(
            selection_policy=policy,
            hr_floor_baseline=floor,
            ndcg_only_best_epoch=best_saved["epoch"],
            ndcg_only_validation=best_saved["validation"],
            zero_gate_fallback_selected=selected["epoch"] == 0,
            selection_seconds=selection_seconds,
        )
    return model, result
