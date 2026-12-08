"""Verify fixed latent-window hyperparameters with a new model seed only."""

import argparse
import copy
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch

PROJECT = Path(__file__).resolve().parents[2]
from full_sequence_data import load_full_dataset  # noqa: E402
from server_train import (  # noqa: E402
    atomic_json,
    atomic_save,
    build_model,
    digest,
    load_checkpoint,
    model_args,
    train_one,
    validate_data,
)
from src.evaluation.ranking import metric, rank_changes  # noqa: E402
from src.experiments.training import (  # noqa: E402
    fm_scores,
    split_history,
    train_adapter,
    train_graph,
)
from src.fusion.scoring import calibrated_mix  # noqa: E402
from src.interest.categories import (  # noqa: E402
    cluster_categories,
    shuffle_observed_categories,
)
from src.interest.window import (  # noqa: E402
    protect_fm_head,
    window_confidence,
    window_probabilities,
    window_rerank,
    window_residual,
)


def frozen_candidate(
    fm, graph, histories, categories, prior, selection, pool, adapted=None
):
    """Apply only reference weights; never select on this seed's metrics."""
    family = selection["fusion_family"]
    if family == "FMRec_NFGCL_fusion":
        first, weight = fm, selection["fm_graph_weight"]
    elif family == "GraphFMRec_NFGCL_fusion":
        if adapted is None:
            raise ValueError("GraphFMRec family requires adapter scores")
        first, weight = adapted, selection["enhanced_graph_weight"]
    else:
        raise ValueError("Unknown frozen fusion family")
    window = selection["window"]
    fused = calibrated_mix(first, graph, weight)
    probability = window_probabilities(
        histories, categories, window["window"], prior
    )
    confidence_mode = window.get("confidence")
    if confidence_mode not in (None, "prior_tv"):
        raise ValueError("Unknown frozen window confidence mode")
    confidence = (
        window_confidence(probability, prior)
        if confidence_mode == "prior_tv"
        else None
    )
    signal = window["signal"]
    if signal not in (
        "probability",
        "probability_lift",
        "probability_residual",
    ):
        raise ValueError("Unknown frozen window signal")
    ranking_signal = (
        window_residual(probability, prior)
        if signal == "probability_residual"
        else probability
    )
    candidate = window_rerank(
        fused,
        ranking_signal,
        categories,
        window["weight"],
        pool,
        prior=prior if window["signal"] == "probability_lift" else None,
        preserve_margins=window.get("preserve_margins", False),
        confidence=confidence,
    )
    if window.get("protected_head", 0):
        candidate = protect_fm_head(fm, candidate, window["protected_head"])
    return fused, candidate


def better(candidate, baseline):
    """Predeclared paired NDCG improvement with nondecreasing HR."""
    return (
        candidate["NDCG@20"] > baseline["NDCG@20"]
        and candidate["HR@20"] >= baseline["HR@20"]
    )


def development_gate(
    metrics, require_reference=False, additional_references=()
):
    """Preserve an optional component comparison before opening audit."""
    if require_reference and "Frozen_reference_window" not in metrics:
        raise ValueError("Component gate requires a frozen reference")
    for name in additional_references:
        if name not in metrics:
            raise ValueError("Missing additional reference: " + name)
    candidate = metrics["Frozen_window"]
    if not better(candidate, metrics["FMRec"]):
        return False
    return (
        not require_reference
        or better(candidate, metrics["Frozen_reference_window"])
    ) and all(
        better(candidate, metrics[name]) for name in additional_references
    )


def audit_gate_summary(
    audit, require_reference=False, additional_references=()
):
    """Report baseline and component evidence separately after frozen audit."""
    if audit is None:
        result = {"baseline": False, "reference": None, "all_required": False}
        if additional_references:
            result["additional_references"] = {
                name: None for name in additional_references
            }
        return result
    baseline = better(audit["Frozen_window"], audit["FMRec"])
    reference = (
        better(audit["Frozen_window"], audit["Frozen_reference_window"])
        if "Frozen_reference_window" in audit
        else None
    )
    if require_reference and reference is None:
        raise ValueError("Component audit requires a frozen reference")
    additional = {}
    for name in additional_references:
        if name not in audit:
            raise ValueError("Missing additional reference: " + name)
        additional[name] = better(audit["Frozen_window"], audit[name])
    result = {
        "baseline": baseline,
        "reference": reference,
        "all_required": baseline
        and (not require_reference or reference)
        and all(additional.values()),
    }
    if additional_references:
        result["additional_references"] = additional
    return result


def category_control_scores(
    fm, graph, histories, variants, selection, pool, adapted=None
):
    """Score all prespecified controls on one shared frozen score array."""
    return {
        name: frozen_candidate(
            fm,
            graph,
            histories,
            categories,
            prior,
            selection,
            pool,
            adapted=adapted,
        )[1]
        for name, (categories, prior) in variants.items()
    }


def execute(cli):
    """Train the frozen family without reselecting fusion or window rules."""
    torch.set_num_threads(cli.threads)
    output = cli.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    reference = cli.reference_run.resolve()
    outer = json.loads(
        (reference / "iteration_protocol.json").read_text("utf-8")
    )
    if outer.get("original_test_used") is not False:
        raise ValueError(
            "Reference must be a training-derived development run"
        )
    prior_protocol = json.loads(
        (reference / "models/protocol.json").read_text("utf-8")
    )
    selection = json.loads(
        (reference / "models/selection.json").read_text("utf-8")
    )
    override_path = reference / "candidate_selection.json"
    reference_window = None
    reference_checkpoint = None
    reference_category_mode = None
    reference_category_seed = None
    additional_category_seeds = []
    if override_path.exists():
        override = json.loads(override_path.read_text("utf-8"))
        if (
            not override["selection_frozen"]
            or override["category_source"] != "latent"
        ):
            raise ValueError(
                "Only frozen latent category candidates supported"
            )
        selection.update(
            fusion_family=override["fusion_family"],
            fm_graph_weight=override["fm_graph_weight"],
            enhanced_graph_weight=override["enhanced_graph_weight"],
            window=override["best"],
        )
        reference_window = override.get("reference_best")
        reference_checkpoint = override.get("reference_adapter_checkpoint")
        reference_category_mode = override.get("reference_category_mode")
        reference_category_seed = override.get("reference_category_seed")
        additional_category_seeds = override.get(
            "additional_reference_category_seeds", []
        )
    require_reference = getattr(cli, "require_reference_gate", False)
    if require_reference and reference_window is None:
        raise ValueError("Component gate requires frozen reference settings")
    if reference_category_mode not in (None, "shuffle_observed"):
        raise ValueError("Unknown reference category mode")
    if reference_category_mode and (
        reference_window is None
        or not isinstance(reference_category_seed, int)
        or isinstance(reference_category_seed, bool)
        or reference_category_seed < 0
    ):
        raise ValueError("Shuffled control requires frozen window and seed")
    if not isinstance(additional_category_seeds, list) or any(
        not isinstance(seed, int) or isinstance(seed, bool) or seed < 0
        for seed in additional_category_seeds
    ):
        raise ValueError(
            "Additional category seeds must be nonnegative integers"
        )
    if additional_category_seeds and (
        reference_category_mode != "shuffle_observed"
        or not require_reference
        or len(set([reference_category_seed, *additional_category_seeds]))
        != len(additional_category_seeds) + 1
    ):
        raise ValueError(
            "Additional controls require component gate and unique seeds"
        )
    additional_names = [
        f"Shuffled_window_seed_{seed}" for seed in additional_category_seeds
    ]
    if selection["window"].get("confidence") not in (None, "prior_tv"):
        raise ValueError("Unknown frozen window confidence mode")
    if selection["window"]["signal"] not in (
        "probability",
        "probability_lift",
        "probability_residual",
    ):
        raise ValueError("Unknown frozen window signal")
    family = selection["fusion_family"]
    if family not in ("FMRec_NFGCL_fusion", "GraphFMRec_NFGCL_fusion"):
        raise ValueError("Unknown frozen fusion family")
    needs_adapter = family == "GraphFMRec_NFGCL_fusion"
    adapter_policy = outer["model_args"].get(
        "adapter_checkpoint_policy", "ndcg"
    )
    if adapter_policy not in ("ndcg", "hr_floor"):
        raise ValueError("Unknown adapter checkpoint policy")
    if adapter_policy == "hr_floor" and not needs_adapter:
        raise ValueError("HR-floor selection requires the adapter family")
    if reference_checkpoint not in (None, "ndcg_best"):
        raise ValueError("Unknown reference adapter checkpoint")
    if reference_checkpoint and (
        not needs_adapter
        or adapter_policy != "hr_floor"
        or reference_window is None
    ):
        raise ValueError("Checkpoint control requires HR-floor adapter family")
    source = Path(outer["model_args"]["data_dir"]) / "ml-100k/dataset.pkl"
    if digest(source) != prior_protocol["source_sha256"]:
        raise ValueError("Reference split file changed")
    data, _ = load_full_dataset(source)
    details = validate_data(data)
    if sorted(data["train"]) != outer["users"]:
        raise ValueError("Verification population changed")
    config = prior_protocol["fm_config"]
    args = model_args(config, data, "baseline", cli.seed, "cpu")
    graph_cli = SimpleNamespace(
        **dict(outer["model_args"], seed=cli.seed, device="cpu")
    )
    protocol = {
        "reference": str(reference),
        "source_sha256": digest(source),
        "population": sorted(data["train"]),
        "details": details,
        "model_seed": cli.seed,
        "fm_config": config,
        "fixed_family": selection["fusion_family"],
        "fixed_graph_weight": selection[
            "enhanced_graph_weight" if needs_adapter else "fm_graph_weight"
        ],
        "fixed_window": selection["window"],
        "fixed_reference_window": reference_window,
        "adapter_trained": needs_adapter,
        "candidate_selection_sha256": (
            digest(override_path) if override_path.exists() else None
        ),
        "budget_minutes": cli.budget_minutes,
        "threads": cli.threads,
        "audit_role": outer.get(
            "verification_audit_role",
            "same training-derived internal audit; "
            "initialization repeat, not new test",
        ),
        "original_test_used": False,
        "runtime_sha256": {
            str(p.relative_to(PROJECT)): digest(p)
            for p in [Path(__file__), *sorted((PROJECT / "src").rglob("*.py"))]
        },
    }
    if require_reference:
        protocol["require_reference_gate"] = True
    if adapter_policy != "ndcg":
        protocol["adapter_checkpoint_policy"] = adapter_policy
    if reference_checkpoint:
        protocol["reference_adapter_checkpoint"] = reference_checkpoint
    if reference_category_mode:
        protocol["reference_category_mode"] = reference_category_mode
        protocol["reference_category_seed"] = reference_category_seed
    if additional_category_seeds:
        protocol["additional_reference_category_seeds"] = (
            additional_category_seeds
        )
    signature = hashlib.sha256(
        json.dumps(protocol, sort_keys=True).encode()
    ).hexdigest()
    path = output / "verification_protocol.json"
    if path.exists() and json.loads(path.read_text("utf-8")) != protocol:
        raise ValueError("Verification output protocol mismatch")
    atomic_json(path, protocol)
    if (output / "verification_result.json").exists():
        print((output / "verification_result.json").read_text("utf-8"))
        return
    previous_total = 0.0
    if cli.state_file:
        previous_total = json.loads(cli.state_file.read_text("utf-8"))[
            "total_training_minutes_upper_bound"
        ]

    def progress(stage, **extra):
        item = {
            "id": output.parent.name,
            "directory": str(output.parent),
            "output": str(output),
            "pid": os.getpid(),
            "stage": stage,
            "process_running": stage != "complete",
            **extra,
        }
        atomic_json(output / "progress.json", item)
        if cli.state_file:
            state = json.loads(cli.state_file.read_text("utf-8"))
            state.update(
                status="active_seed_verification_" + stage,
                active_iteration=item,
            )
            atomic_json(cli.state_file, state)

    def spent():
        total = 0.0
        for stage in ("baseline", "nfgcl", "graph_fm"):
            path = output / stage / "history.json"
            if path.exists():
                total += sum(
                    row["seconds"]
                    for row in json.loads(path.read_text("utf-8"))
                )
        return total

    progress("baseline_training")
    remaining = max(0.0, cli.budget_minutes * 60 - spent())
    baseline_deadline = time.monotonic() + 0.55 * remaining
    while True:
        result = train_one(
            data, args, output / "baseline", "torch", signature, stop_after=1
        )
        history = json.loads(
            (output / "baseline/history.json").read_text("utf-8")
        )
        if (
            result["completed"]
            or time.monotonic() + history[-1]["seconds"] > baseline_deadline
        ):
            break
    progress("graph_training")
    graph, graph_result = train_graph(
        data,
        graph_cli,
        output / "nfgcl",
        time.monotonic() + 0.2 * max(0.0, cli.budget_minutes * 60 - spent()),
        signature,
    )
    baseline = build_model(args)
    baseline.load_state_dict(
        load_checkpoint(output / "baseline/best.pt")["model_state_dict"]
    )
    baseline.requires_grad_(False).eval()
    with torch.no_grad():
        gs = graph.scores(torch.arange(len(data["train"]))).cpu()
        graph_items = graph.representations()[0][graph.user_count :].cpu()
    enhanced, hybrid_result = None, None
    control = None
    if needs_adapter:
        progress("adapter_training")
        enhanced, hybrid_result = train_adapter(
            baseline,
            graph_items,
            data,
            args,
            graph_cli,
            output / "graph_fm",
            time.monotonic()
            + 0.9 * max(0.0, cli.budget_minutes * 60 - spent()),
            signature,
        )
        if reference_checkpoint:
            control = copy.deepcopy(enhanced)
            control.load_state_dict(
                load_checkpoint(output / "graph_fm/ndcg_best.pt")["model"]
            )
            control.requires_grad_(False).eval()
    histories, labels = split_history(data, "val")
    fm = fm_scores(baseline, histories, args)
    adapted = (
        fm_scores(enhanced, histories, args) if enhanced is not None else None
    )
    control_scoring_seconds = 0.0
    control_adapted = None
    if control is not None:
        control_started = time.monotonic()
        control_adapted = fm_scores(control, histories, args)
        control_scoring_seconds += time.monotonic() - control_started
    counts = torch.bincount(
        torch.tensor([i for seq in data["train"].values() for i in seq]),
        minlength=len(data["smap"]) + 1,
    ).float()
    categories, centers = cluster_categories(
        graph_items, counts, graph_cli.categories, cli.seed
    )
    prior = (counts @ categories + 1) / (counts.sum() + graph_cli.categories)
    reference_categories, reference_prior = categories, prior
    if reference_category_mode:
        reference_categories = shuffle_observed_categories(
            categories, counts, reference_category_seed
        )
        reference_prior = (counts @ reference_categories + 1) / (
            counts.sum() + graph_cli.categories
        )
    additional_variants = {}
    for seed, name in zip(additional_category_seeds, additional_names):
        control_categories = shuffle_observed_categories(
            categories, counts, seed
        )
        control_prior = (counts @ control_categories + 1) / (
            counts.sum() + graph_cli.categories
        )
        additional_variants[name] = (control_categories, control_prior)
    fused, candidate = frozen_candidate(
        fm,
        gs,
        histories,
        categories,
        prior,
        selection,
        graph_cli.pool,
        adapted=adapted,
    )
    development = {
        "FMRec": metric(fm, labels),
        "NFGCL": metric(gs, labels),
        "Frozen_fusion": metric(fused, labels),
        "Frozen_window": metric(candidate, labels),
    }
    development_changes = rank_changes(fm, candidate, labels)
    reference_changes = None
    zero_gate_scores = None
    zero_gate_changes = None
    if adapted is not None:
        development["GraphFMRec"] = metric(adapted, labels)
    if reference_window is not None:
        _, ablation = frozen_candidate(
            fm,
            gs,
            histories,
            reference_categories,
            reference_prior,
            dict(selection, window=reference_window),
            graph_cli.pool,
            adapted=control_adapted if control is not None else adapted,
        )
        development["Frozen_reference_window"] = metric(ablation, labels)
        reference_changes = rank_changes(ablation, candidate, labels)
    if control is not None:
        development["NDCG_only_GraphFMRec"] = metric(control_adapted, labels)
        _, zero_gate_scores = frozen_candidate(
            fm,
            gs,
            histories,
            categories,
            prior,
            selection,
            graph_cli.pool,
            adapted=fm,
        )
        development["Zero_gate_window"] = metric(zero_gate_scores, labels)
        zero_gate_changes = rank_changes(zero_gate_scores, candidate, labels)
    additional_development_changes = {}
    for name, scores in category_control_scores(
        fm,
        gs,
        histories,
        additional_variants,
        dict(selection, window=reference_window),
        graph_cli.pool,
        adapted=control_adapted if control is not None else adapted,
    ).items():
        development[name] = metric(scores, labels)
        additional_development_changes[name] = rank_changes(
            scores, candidate, labels
        )
    gate = development_gate(development, require_reference, additional_names)
    atomic_json(
        output / "frozen_development.json",
        {
            "metrics": development,
            "passes_gate": gate,
            "hyperparameters_reselected": False,
        },
    )
    atomic_save(
        output / "development_scores.pt",
        {
            "FMRec": fm,
            "candidate": candidate,
            "fusion": fused,
            "labels": labels,
        },
    )
    category_snapshot = {
        "categories": categories,
        "centers": centers,
        "prior": prior,
    }
    if reference_category_mode:
        category_snapshot.update(
            reference_categories=reference_categories,
            reference_prior=reference_prior,
            reference_category_seed=reference_category_seed,
        )
    if additional_variants:
        category_snapshot["additional_references"] = {
            name: {"categories": cat, "prior": p}
            for name, (cat, p) in additional_variants.items()
        }
    atomic_save(output / "categories.pt", category_snapshot)
    audit = None
    if gate:
        progress("frozen_audit")
        histories, labels = split_history(data, "test")
        fm = fm_scores(baseline, histories, args)
        adapted = (
            fm_scores(enhanced, histories, args)
            if enhanced is not None
            else None
        )
        control_adapted = None
        if control is not None:
            control_started = time.monotonic()
            control_adapted = fm_scores(control, histories, args)
            control_scoring_seconds += time.monotonic() - control_started
        fused, candidate = frozen_candidate(
            fm,
            gs,
            histories,
            categories,
            prior,
            selection,
            graph_cli.pool,
            adapted=adapted,
        )
        audit = {
            "FMRec": metric(fm, labels),
            "Frozen_fusion": metric(fused, labels),
            "Frozen_window": metric(candidate, labels),
            "rank_changes": rank_changes(fused, candidate, labels),
            "rank_changes_vs_fmrec": rank_changes(fm, candidate, labels),
        }
        if reference_window is not None:
            _, ablation = frozen_candidate(
                fm,
                gs,
                histories,
                reference_categories,
                reference_prior,
                dict(selection, window=reference_window),
                graph_cli.pool,
                adapted=control_adapted if control is not None else adapted,
            )
            audit["Frozen_reference_window"] = metric(ablation, labels)
            audit["rank_changes_vs_reference"] = rank_changes(
                ablation, candidate, labels
            )
        if control is not None:
            audit["NDCG_only_GraphFMRec"] = metric(control_adapted, labels)
            _, zero_gate_audit = frozen_candidate(
                fm,
                gs,
                histories,
                categories,
                prior,
                selection,
                graph_cli.pool,
                adapted=fm,
            )
            audit["Zero_gate_window"] = metric(zero_gate_audit, labels)
            audit["rank_changes_vs_zero_gate"] = rank_changes(
                zero_gate_audit, candidate, labels
            )
        for name, scores in category_control_scores(
            fm,
            gs,
            histories,
            additional_variants,
            dict(selection, window=reference_window),
            graph_cli.pool,
            adapted=control_adapted if control is not None else adapted,
        ).items():
            audit[name] = metric(scores, labels)
            audit["rank_changes_vs_" + name] = rank_changes(
                scores, candidate, labels
            )
        atomic_save(
            output / "audit_scores.pt",
            {
                "FMRec": fm,
                "candidate": candidate,
                "fusion": fused,
                "labels": labels,
            },
        )
        atomic_json(output / "audit_result.json", audit)
    audit_gates = audit_gate_summary(
        audit, require_reference, additional_names
    )
    passed = audit_gates["baseline"]
    record = {
        "protocol": protocol,
        "development": development,
        "development_passed": gate,
        "audit": audit,
        "audit_passed": passed,
        "audit_reference_passed": audit_gates["reference"],
        "audit_all_required_passed": audit_gates["all_required"],
        "hyperparameters_reselected": False,
        "training_seconds": spent(),
        "model_training": {
            "baseline": result,
            "nfgcl": graph_result,
            "graph_fm": hybrid_result,
        },
        "development_rank_changes_vs_fmrec": development_changes,
        "original_test_evaluated": False,
        "cumulative_training_minutes_upper_bound": previous_total
        + spent() / 60,
        "decision": (
            "needs_third_prespecified_seed"
            if audit_gates["all_required"]
            else "needs_algorithm_improvement"
        ),
    }
    if control is not None:
        record["development_rank_changes_vs_reference"] = reference_changes
        record["development_rank_changes_vs_zero_gate"] = zero_gate_changes
        record["checkpoint_control_scoring_seconds"] = control_scoring_seconds
    if additional_names:
        record["audit_additional_reference_passed"] = audit_gates[
            "additional_references"
        ]
        record["development_rank_changes_vs_additional_references"] = (
            additional_development_changes
        )
    atomic_json(output / "verification_result.json", record)
    progress("complete", decision=record["decision"])
    if cli.state_file:
        state = json.loads(cli.state_file.read_text("utf-8"))
        state.update(
            total_training_minutes_upper_bound=record[
                "cumulative_training_minutes_upper_bound"
            ],
            next_phase=record["decision"],
            current_candidate_requires_improvement=not audit_gates[
                "all_required"
            ],
        )
        state["training_seconds_used"] = (
            state["total_training_minutes_upper_bound"] * 60
        )
        state.setdefault("iterations", []).append(
            {
                "directory": str(output.parent),
                "result": str(output / "verification_result.json"),
                "decision": record["decision"],
                "training_seconds": spent(),
                "development": development,
                "audit": audit,
            }
        )
        atomic_json(cli.state_file, state)
    print("VERIFICATION_RESULT", json.dumps(record), flush=True)


def main():
    """Run a fixed-population, fixed-hyperparameter seed repeat on CPU."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference_run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--budget_minutes", type=float, default=60)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--state_file", type=Path)
    parser.add_argument(
        "--require_reference_gate",
        action="store_true",
        help="Require candidate to beat both FMRec and frozen reference",
    )
    execute(parser.parse_args())


if __name__ == "__main__":
    main()
