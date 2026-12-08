"""Cropped, timed CPU pilot: NFGCL -> graph/FM hybrids -> window reranking.

This is an additional experimental entrypoint; protected main.py is unchanged.
All methods share cropped users, history, holdouts and full original catalog.
"""

import argparse
import hashlib
import json
import math
import pickle
import random
import time
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from full_sequence_data import full_train_loader, load_full_dataset
from nfgcl_fmrec import (
    NFGCL,
    GraphFMRec,
    PositiveAwareNFGCL,
    calibrated_mix,
    cluster_categories,
    normalized_graph,
    window_probabilities,
    window_rerank,
)
from server_train import (
    ROOT,
    atomic_json,
    atomic_save,
    build_model,
    cpu_model_state,
    digest,
    finite_or_raise,
    load_checkpoint,
    model_args,
    restore_rng,
    rng_state,
    seed_all,
    train_one,
    validate_data,
)


def metric(scores, labels):
    """Full-catalog metrics with stable ascending-item-ID tie resolution."""
    order = (
        torch.argsort(scores[:, 1:], dim=1, descending=True, stable=True) + 1
    )
    ranks = order.eq(labels.reshape(-1, 1)).float().argmax(1) + 1
    result = {}
    for cutoff in (5, 10, 20):
        hits = ranks <= cutoff
        result[f"HR@{cutoff}"] = 100 * hits.float().mean().item()
        result[f"NDCG@{cutoff}"] = (
            100 * (hits / torch.log2(ranks.float() + 1)).mean().item()
        )
    return result


def target_ranks(scores, labels):
    """Return one-based ranks in deterministic catalog order."""
    order = (
        torch.argsort(scores[:, 1:], dim=1, descending=True, stable=True) + 1
    )
    return order.eq(labels.reshape(-1, 1)).float().argmax(1) + 1


def crop_data(source, users, max_train, seed):
    """Sample users independently of labels; keep recent train and holdouts."""
    if users < 2 or max_train < 2:
        raise ValueError("At least two users and two training events required")
    keys = sorted(source["train"])
    selected = sorted(random.Random(seed).sample(keys, min(users, len(keys))))
    result = {"smap": dict(source["smap"])}
    for split in ("train", "val", "test"):
        result[split] = {
            user: (
                [int(v) for v in source[split][user]][-max_train:]
                if split == "train"
                else [int(v) for v in source[split][user]]
            )
            for user in selected
        }
    validate_data(result)
    return result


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


def select_mix(first, graph, labels):
    """Select a convex score fusion using validation NDCG, preferring zero."""
    best, rows = None, []
    for weight in (0.0, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0):
        scores = calibrated_mix(first, graph, weight)
        metrics = metric(scores, labels)
        row = {"graph_weight": weight, "validation": metrics}
        rows.append(row)
        if best is None or metrics["NDCG@20"] > best[0]:
            best = metrics["NDCG@20"], weight, scores
    return best[1], best[2], rows


def rank_changes(before, after, labels):
    """Explain Top-20 entrants, exits, candidate ceiling and target ranks."""
    old = target_ranks(before, labels)
    new = target_ranks(after, labels)
    first = (
        torch.argsort(before[:, 1:], descending=True, stable=True)[:, :20] + 1
    )
    second = (
        torch.argsort(after[:, 1:], descending=True, stable=True)[:, :20] + 1
    )
    entrants = (~second.unsqueeze(-1).eq(first.unsqueeze(1)).any(-1)).sum(1)
    return {
        "targets_entered_top20": int(((old > 20) & (new <= 20)).sum()),
        "targets_exited_top20": int(((old <= 20) & (new > 20)).sum()),
        "users_with_changed_top20": int((entrants > 0).sum()),
        "total_catalog_entrants": int(entrants.sum()),
        "target_ranks_before": old.tolist(),
        "target_ranks_after": new.tolist(),
    }


def run(cli):
    """Execute an auditable pilot while preserving original files."""
    started = time.monotonic()
    torch.set_num_threads(cli.threads)
    seed_all(cli.seed)
    output = cli.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    source = cli.data_dir / cli.dataset / "dataset.pkl"
    data, mapping = load_full_dataset(source)
    cropped = crop_data(data, cli.users, cli.max_train, cli.seed)
    metadata = validate_data(cropped)
    config = json.loads((ROOT / "configs/server_native128.json").read_text())
    config.update(
        hidden_size=cli.dimension,
        epochs=cli.epochs,
        min_epochs=min(20, cli.epochs),
        patience=15,
        batch_size=cli.batch_size,
    )
    if cli.smoke:
        config.update(num_blocks=2, last=1, max_len=10, sample_N=2)
    protocol = {
        "cli": {
            k: str(v) if isinstance(v, Path) else v
            for k, v in vars(cli).items()
            if k != "evaluate_test"
        },
        "source_sha256": digest(source),
        "crop": metadata,
        "source_users": sorted(cropped["train"]),
        "fm_config": config,
        "mapping": mapping,
        "tie_policy": "stable ascending item ID",
        "graph_information": (
            "offline training-only collaborative prior; "
            "not prefix-causal graph"
        ),
        "category_semantics": "latent training-only graph embedding clusters",
        "status": "cropped exploratory pilot, not paper-scale replication",
        "runtime_sha256": {
            p: digest(ROOT / "src" / p)
            for p in (
                "nfgcl_fmrec.py",
                "server_nfgcl_fmrec.py",
                "server_train.py",
                "model.py",
                "fmrec.py",
                "full_sequence_data.py",
                "trainer.py",
                "utils.py",
                "stable_optimizer.py",
            )
        },
    }
    import hashlib

    signature = hashlib.sha256(
        json.dumps(protocol, sort_keys=True).encode()
    ).hexdigest()
    manifest = output / "protocol.json"
    if manifest.exists() and json.loads(manifest.read_text()) != protocol:
        raise ValueError(
            "Output belongs to different source/data/config; choose new output"
        )
    atomic_json(manifest, protocol)
    with (output / "dataset_cropped.pkl").open("wb") as stream:
        pickle.dump(cropped, stream)
    print("CROP", json.dumps(metadata), flush=True)

    # Budget counts actual completed epoch times across resumed invocations.
    def spent():
        total = 0.0
        for stage in ("baseline", "nfgcl", "graph_fm"):
            path = output / stage / "history.json"
            if path.exists():
                total += sum(
                    row["seconds"] for row in json.loads(path.read_text())
                )
        return total

    budget = cli.budget_minutes * 60
    previous_used = spent()
    remaining = max(0.0, budget - previous_used)
    if remaining == 0 and not (output / "selection.json").exists():
        raise RuntimeError("Training budget exhausted before selection")
    args = model_args(config, cropped, "baseline", cli.seed, cli.device)
    args.dataset = cli.dataset
    base_dir = output / "baseline"
    frozen = (output / "selection.json").exists()
    baseline_deadline = time.monotonic() + remaining * 0.55
    if frozen:
        result = json.loads((base_dir / "training_result.json").read_text())
    while not frozen:
        result = train_one(
            cropped, args, base_dir, "torch", signature, stop_after=1
        )
        if result["completed"] or time.monotonic() >= baseline_deadline:
            break
        times = json.loads((base_dir / "history.json").read_text())
        if time.monotonic() + times[-1]["seconds"] > baseline_deadline:
            break
    baseline = build_model(args)
    baseline.load_state_dict(
        load_checkpoint(base_dir / "best.pt")["model_state_dict"]
    )
    baseline.requires_grad_(False).eval()
    remaining = max(0.0, budget - spent())
    graph, graph_result = train_graph(
        cropped,
        cli,
        output / "nfgcl",
        0 if frozen else time.monotonic() + remaining * 0.2,
        signature,
    )
    with torch.no_grad():
        graph_items = graph.representations()[0][graph.user_count :].detach()
    remaining = max(0.0, budget - spent())
    hybrid, hybrid_result = train_adapter(
        baseline,
        graph_items,
        cropped,
        args,
        cli,
        output / "graph_fm",
        0 if frozen else time.monotonic() + remaining * 0.9,
        signature,
    )
    histories, labels = split_history(cropped, "val")
    fm = fm_scores(baseline, histories, args)
    enhanced = fm_scores(hybrid, histories, args)
    with torch.no_grad():
        gs = graph.scores(
            torch.arange(len(histories), device=cli.device)
        ).cpu()
    weight, mixed, grid = select_mix(fm, gs, labels)
    enhanced_weight, enhanced_mixed, enhanced_grid = select_mix(
        enhanced, gs, labels
    )
    arms = {
        "FMRec": fm,
        "NFGCL": gs,
        "GraphFMRec": enhanced,
        "FMRec_NFGCL_fusion": mixed,
        "GraphFMRec_NFGCL_fusion": enhanced_mixed,
    }
    # Select the fusion family first, independently of window probabilities.
    family = max(
        ("FMRec_NFGCL_fusion", "GraphFMRec_NFGCL_fusion"),
        key=lambda name: metric(arms[name], labels)["NDCG@20"],
    )
    chosen = arms[family]
    counts = torch.bincount(
        torch.tensor([i for seq in cropped["train"].values() for i in seq]),
        minlength=len(cropped["smap"]) + 1,
    ).float()
    categories, centers = cluster_categories(
        graph_items.cpu(), counts, cli.categories, cli.seed
    )
    prior = (counts @ categories + 1) / (counts.sum() + cli.categories)
    best = {
        "weight": 0.0,
        "window": cli.windows[0],
        "signal": "probability",
        "validation": metric(chosen, labels),
    }
    reranked, window_grid = chosen, []
    for window in cli.windows:
        probabilities = window_probabilities(
            histories, categories, window, prior
        )
        for amount in (0.0, 0.1, 0.25, 0.5, 0.75):
            scores = window_rerank(
                chosen, probabilities, categories, amount, cli.pool
            )
            metrics = metric(scores, labels)
            row = {
                "window": window,
                "weight": amount,
                "signal": "probability",
                "validation": metrics,
            }
            window_grid.append(row)
            if metrics["NDCG@20"] > best["validation"]["NDCG@20"]:
                best, reranked = row, scores
    raw_window_best = dict(best)
    diagnosis = {
        "triggered": best["weight"] == 0,
        "options": [
            "A: use bounded probability lift against training category "
            "prior to reduce broad-category popularity bias",
            "B: increase candidate pool; helps only if missed targets "
            "are outside current pool",
            "C: add more window lengths or categories; increases "
            "validation search and fragmentation risk",
        ],
        "raw_probability_best": raw_window_best,
    }
    if best["weight"] == 0:
        diagnosis.update(
            chosen="A",
            reason=(
                "Raw category-frequency reranking did not improve validation "
                "NDCG; first test prior-relative signal without changing "
                "data, graph or candidate pool"
            ),
        )
        for window in cli.windows:
            probabilities = window_probabilities(
                histories, categories, window, prior
            )
            for amount in (0.1, 0.25, 0.5, 0.75):
                scores = window_rerank(
                    chosen,
                    probabilities,
                    categories,
                    amount,
                    cli.pool,
                    prior=prior,
                )
                metrics = metric(scores, labels)
                row = {
                    "window": window,
                    "weight": amount,
                    "signal": "probability_lift",
                    "validation": metrics,
                }
                window_grid.append(row)
                if metrics["NDCG@20"] > best["validation"]["NDCG@20"]:
                    best, reranked = row, scores
    arms["Window_reranked"] = reranked
    selection = {
        "signature": signature,
        "fusion_family": family,
        "fm_graph_weight": weight,
        "enhanced_graph_weight": enhanced_weight,
        "window": best,
        "candidate_pool": cli.pool,
        "fm_graph_grid": grid,
        "enhanced_graph_grid": enhanced_grid,
        "window_grid": window_grid,
        "diagnosis_and_improvement": diagnosis,
        "validation": {name: metric(s, labels) for name, s in arms.items()},
        "validation_rank_changes": rank_changes(chosen, reranked, labels),
        "training": {
            "baseline": result,
            "nfgcl": graph_result,
            "graph_fm": hybrid_result,
        },
        "training_seconds_used": spent(),
        "wall_seconds": time.monotonic() - started,
        "test_used_for_selection": False,
    }
    # Save all frozen selection artifacts before opening test labels.
    atomic_save(
        output / "categories.pt",
        {
            "categories": categories,
            "centers": centers,
            "prior": prior,
            "signature": signature,
        },
    )
    atomic_save(
        output / "validation_scores.pt", {"scores": arms, "labels": labels}
    )
    if frozen:
        previous = json.loads((output / "selection.json").read_text())
        if (
            previous["signature"] != signature
            or previous["window"] != best
            or previous["fusion_family"] != family
            or previous["fm_graph_weight"] != weight
            or previous["enhanced_graph_weight"] != enhanced_weight
        ):
            raise ValueError(
                "Selection changed after test; refusing reevaluation"
            )
    atomic_json(output / "selection.json", selection)
    if cli.evaluate_test and not (output / "test_result.json").exists():
        histories, test_labels = split_history(cropped, "test")
        test_fm = fm_scores(baseline, histories, args)
        test_enhanced = fm_scores(hybrid, histories, args)
        test_arms = {
            "FMRec": test_fm,
            "NFGCL": gs,
            "GraphFMRec": test_enhanced,
            "FMRec_NFGCL_fusion": calibrated_mix(test_fm, gs, weight),
            "GraphFMRec_NFGCL_fusion": calibrated_mix(
                test_enhanced, gs, enhanced_weight
            ),
        }
        test_chosen = test_arms[family]
        probabilities = window_probabilities(
            histories, categories, best["window"], prior
        )
        test_reranked = window_rerank(
            test_chosen,
            probabilities,
            categories,
            best["weight"],
            cli.pool,
            prior=prior if best["signal"] == "probability_lift" else None,
        )
        test_arms["Window_reranked"] = test_reranked
        atomic_save(
            output / "test_scores.pt",
            {
                "scores": test_arms,
                "labels": test_labels,
                "probabilities": probabilities,
            },
        )
        atomic_json(
            output / "test_result.json",
            {
                "signature": signature,
                "selection_frozen": True,
                "metrics": {
                    name: metric(s, test_labels)
                    for name, s in test_arms.items()
                },
                "rank_changes": rank_changes(
                    test_chosen, test_reranked, test_labels
                ),
            },
        )
    print("SELECTION", json.dumps(selection), flush=True)
    if (output / "test_result.json").exists():
        print("TEST", (output / "test_result.json").read_text(), flush=True)
    return selection


def main():
    """Parse a bounded pilot run; original data and experiments stay intact."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        choices=["ml-100k", "amazon_beauty", "steam", "yelp"],
        default="ml-100k",
    )
    parser.add_argument(
        "--data_dir", type=Path, default=ROOT / "datasets/data"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--users", type=int, default=128)
    parser.add_argument("--max_train", type=int, default=80)
    parser.add_argument("--dimension", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--graph_epochs", type=int, default=200)
    parser.add_argument("--hybrid_epochs", type=int, default=40)
    parser.add_argument("--budget_minutes", type=float, default=60)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--graph_lr", type=float, default=0.001)
    parser.add_argument("--adapter_lr", type=float, default=0.001)
    parser.add_argument("--graph_eps", type=float, default=0.1)
    parser.add_argument("--off_rate", type=float, default=0.01)
    parser.add_argument("--uniformity", type=float, default=0.1)
    parser.add_argument("--categories", type=int, default=8)
    parser.add_argument("--windows", type=int, nargs="+", default=[10, 20, 50])
    parser.add_argument("--pool", type=int, default=100)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1997)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--evaluate_test", action="store_true")
    parser.add_argument("--positive_aware", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    cli = parser.parse_args()
    if (
        min(
            cli.epochs,
            cli.graph_epochs,
            cli.hybrid_epochs,
            cli.dimension,
            cli.batch_size,
            cli.categories,
            cli.threads,
        )
        < 1
        or cli.budget_minutes <= 0
    ):
        parser.error("Positive epochs, dimensions and budget required")
    if cli.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable; use CPU for the local pilot")
    run(cli)


if __name__ == "__main__":
    main()
