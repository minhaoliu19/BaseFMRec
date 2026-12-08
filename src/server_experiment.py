"""Full-population FP32 graph/FMRec experiments with streamed evaluation.

Only validation selects checkpoints. Original test targets are never evaluated.
An optional audit can use targets derived exclusively from original training.
"""

import argparse
import copy
import csv
import gc
import hashlib
import itertools
import json
import math
import os
import random
import statistics
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.utils.data import DataLoader, Dataset

from full_sequence_data import load_full_dataset
from nfgcl_fmrec import (
    calibrated_mix,
    cluster_categories,
    window_probabilities,
    window_rerank,
)
from server_nfgcl_fmrec import target_ranks, train_adapter, train_graph
from server_train import (
    atomic_json,
    atomic_save,
    build_model,
    digest,
    environment,
    load_checkpoint,
    model_args,
    restore_rng,
    rng_state,
    seed_all,
    train_one,
    validate_config,
    validate_data,
)

ROOT = Path(__file__).resolve().parents[1]
CUTOFFS = (5, 10, 20)


class HistoryRows(Dataset):
    """Pad lazily and preserve sorted user/target alignment."""

    def __init__(self, data, max_len, split="val"):
        self.data = data
        self.users = sorted(data["train"])
        self.max_len = max_len
        self.split = split

    def __len__(self):
        return len(self.users)

    def visible(self, index):
        """Return only events visible before the prediction target."""
        user = self.users[index]
        history = self.data["train"][user]
        if self.split == "test":
            history = list(history) + self.data["val"][user]
        return history

    def __getitem__(self, index):
        history = self.visible(index)[-self.max_len :]
        tokens = [0] * (self.max_len - len(history)) + list(history)
        label = self.data[self.split][self.users[index]][0]
        return (
            torch.tensor(tokens, dtype=torch.long),
            torch.tensor(label, dtype=torch.long),
        )


def model_score_batches(model, data, args, split="val"):
    """Yield CPU scores with one private inference random stream.

    Each model retains its own RNG state between batches. Interleaving two
    generators therefore matches two complete paired inference calls, without
    retaining a users-by-catalog matrix or leaking RNG into training.
    """
    previous = rng_state()
    was_training = model.training
    try:
        seed_all(args.random_seed + 10000)
        model.eval()
        loader = DataLoader(
            HistoryRows(data, args.max_len, split),
            batch_size=args.eval_batch_size,
            shuffle=False,
            num_workers=0,
        )
        iterator = iter(loader)
        current = rng_state()
        restore_rng(previous)
        for tokens, labels in iterator:
            ambient = rng_state()
            try:
                restore_rng(current)
                with torch.no_grad():
                    tokens = tokens.to(args.device)
                    dummy = tokens.new_zeros((len(tokens), 1))
                    representation = model(tokens, dummy, train_flag=False)[1]
                    scores = model.fm_rep_pre(representation)
                    if not torch.isfinite(scores[:, 1:]).all():
                        raise FloatingPointError("Nonfinite catalog scores")
                    scores[:, 0] = -torch.inf
                    scores = scores.detach().cpu()
                current = rng_state()
            finally:
                restore_rng(ambient)
            yield scores, labels
    finally:
        model.train(was_training)
        # Every yield already restores ambient RNG; never roll another
        # interleaved generator back to this generator's creation state.


class MetricSums:
    """Accumulate exact hit counts and double precision ranking discounts."""

    def __init__(self):
        self.count = 0
        self.hits = {cutoff: 0 for cutoff in CUTOFFS}
        self.discounts = {cutoff: 0.0 for cutoff in CUTOFFS}

    def add(self, ranks):
        """Add one full-catalog batch, including every target in that batch."""
        self.count += len(ranks)
        discount = 1 / torch.log2(ranks.double() + 1)
        for cutoff in CUTOFFS:
            mask = ranks <= cutoff
            self.hits[cutoff] += int(mask.sum())
            self.discounts[cutoff] += float(discount[mask].sum())

    def result(self):
        """Return percentage metrics, refusing an empty evaluation."""
        if not self.count:
            raise ValueError("Empty evaluation population")
        result = {}
        for cutoff in CUTOFFS:
            result[f"HR@{cutoff}"] = 100 * self.hits[cutoff] / self.count
            result[f"NDCG@{cutoff}"] = (
                100 * self.discounts[cutoff] / self.count
            )
        return result


def model_metrics(model, data, args):
    """Score an adapter on validation without retaining catalog arrays."""
    total = MetricSums()
    for scores, labels in model_score_batches(model, data, args):
        total.add(target_ranks(scores, labels))
    if total.count != len(data["train"]):
        raise RuntimeError("Incomplete adapter validation")
    return total.result()


def graph_metrics(model, data, batch_size):
    """Propagate once, then evaluate graph users in full-catalog batches."""
    total = MetricSums()
    users = sorted(data["train"])
    with torch.no_grad():
        table = model.representations()[0]
        items = table[model.user_count :]
        for start in range(0, len(users), batch_size):
            keys = users[start : start + batch_size]
            scores = (table[start : start + len(keys)] @ items.T).cpu()
            scores[:, 0] = -torch.inf
            if not torch.isfinite(scores[:, 1:]).all():
                raise FloatingPointError("Nonfinite graph validation")
            labels = torch.tensor([data["val"][key][0] for key in keys])
            total.add(target_ranks(scores, labels))
    if total.count != len(users):
        raise RuntimeError("Incomplete graph validation")
    return total.result()


def evaluate_family(
    baseline,
    adapter,
    graph,
    data,
    args,
    selection,
    categories,
    prior,
    pool,
    path,
    split="val",
):
    """Pair all methods on shared batches and export actual target ranks."""
    rows = HistoryRows(data, args.max_len, split)
    first = model_score_batches(baseline, data, args, split)
    second = (
        model_score_batches(adapter, data, args, split)
        if adapter is not None
        else None
    )
    sums = {}
    changes = {
        name: {"targets_entered_top20": 0, "targets_exited_top20": 0}
        for name in ("FMRec", "Frozen_fusion")
    }
    temporary = path.with_suffix(".csv.part")
    path.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        table = graph.representations()[0]
    item_table = table[graph.user_count :]
    seen = 0
    try:
        with temporary.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            names = ["FMRec", "NFGCL"]
            if adapter is not None:
                names.append("GraphFMRec")
            names.extend(["Frozen_fusion", "Frozen_window"])
            writer.writerow(["user", "target", *names])
            for fm, labels in first:
                size = len(labels)
                with torch.no_grad():
                    gs = (table[seen : seen + size] @ item_table.T).cpu()
                gs[:, 0] = -torch.inf
                scores = {"FMRec": fm, "NFGCL": gs}
                adapted = None
                if second is not None:
                    adapted, other_labels = next(second)
                    if not torch.equal(labels, other_labels):
                        raise RuntimeError("Paired evaluation misaligned")
                    scores["GraphFMRec"] = adapted
                use_adapter = (
                    selection["fusion_family"] == "GraphFMRec_NFGCL_fusion"
                )
                weight = selection[
                    (
                        "enhanced_graph_weight"
                        if use_adapter
                        else "fm_graph_weight"
                    )
                ]
                fused = calibrated_mix(
                    adapted if use_adapter else fm, gs, weight
                )
                window = selection["window"]
                histories = [
                    rows.visible(index) for index in range(seen, seen + size)
                ]
                probabilities = window_probabilities(
                    histories, categories, window["window"], prior
                )
                candidate = window_rerank(
                    fused,
                    probabilities,
                    categories,
                    window["weight"],
                    pool,
                    preserve_margins=window["preserve_margins"],
                )
                scores.update(Frozen_fusion=fused, Frozen_window=candidate)
                ranks = {}
                for name, values in scores.items():
                    if not torch.isfinite(values[:, 1:]).all():
                        raise FloatingPointError("Nonfinite paired score")
                    ranks[name] = target_ranks(values, labels)
                    sums.setdefault(name, MetricSums()).add(ranks[name])
                after = ranks["Frozen_window"]
                for name, values in changes.items():
                    before = ranks[name]
                    values["targets_entered_top20"] += int(
                        ((before > 20) & (after <= 20)).sum()
                    )
                    values["targets_exited_top20"] += int(
                        ((before <= 20) & (after > 20)).sum()
                    )
                for offset in range(size):
                    writer.writerow(
                        [
                            rows.users[seen + offset],
                            int(labels[offset]),
                            *(int(ranks[name][offset]) for name in names),
                        ]
                    )
                seen += size
        if seen != len(rows):
            raise RuntimeError("Incomplete paired full-catalog evaluation")
        temporary.replace(path)
    finally:
        first.close()
        if second is not None:
            second.close()
    return {
        "metrics": {name: total.result() for name, total in sums.items()},
        "rank_changes": changes,
        "users": seen,
        "target_ranks_csv": str(path),
    }


def load_data(cli):
    """Keep every selected user's prefixes; never sample catalog items."""
    source = cli.data_dir.resolve() / cli.dataset / "dataset.pkl"
    original, mapping = load_full_dataset(source)
    users = sorted(original["train"])
    if cli.users:
        users = sorted(
            random.Random(cli.selection_seed).sample(
                users, min(cli.users, len(users))
            )
        )
    data = {"smap": dict(original["smap"])}
    for split in ("train", "val", "test"):
        data[split] = {key: list(original[split][key]) for key in users}
    for key in users:
        history = data["train"][key]
        if cli.max_train:
            history = history[-cli.max_train :]
        if cli.holdout_offset:
            history = history[: -cli.holdout_offset]
        if cli.protocol == "train_holdout":
            if len(history) < 4:
                raise ValueError(
                    "Training-only audit needs four events per user; "
                    "no users were skipped. Use original_validation "
                    "or reduce the requested crop/offset."
                )
            data["val"][key] = history[-2:-1]
            data["test"][key] = history[-1:]
            history = history[:-2]
        data["train"][key] = history
    details = validate_data(data)
    details.update(
        dataset=cli.dataset,
        source_users=len(original["train"]),
        train_interactions=sum(map(len, data["train"].values())),
        candidate_items=len(data["smap"]),
        all_users=not cli.users,
        history_crop=cli.max_train or None,
        all_eligible_prefixes_required=True,
        original_test_used=False,
    )
    return data, source, mapping, details


def stage_complete(directory, maximum, patience):
    """Distinguish an epoch-boundary pause from actual early stopping."""
    path = directory / "history.json"
    history = json.loads(path.read_text("utf-8")) if path.exists() else []
    if len(history) >= maximum:
        return True
    best, bad = -math.inf, 0
    for row in history:
        score = row["validation"]["NDCG@20"]
        if score > best:
            best, bad = score, 0
        else:
            bad += 1
    return bool(history) and bad >= patience


def training_seconds(directory):
    """Count each completed epoch once across resumes and stages."""
    total = 0.0
    for name in ("baseline", "nfgcl", "graph_fm"):
        path = directory / name / "history.json"
        if path.exists():
            total += sum(
                row["seconds"] for row in json.loads(path.read_text("utf-8"))
            )
    return total


class OutputLock:
    """Prevent two server commands from writing the same experiment."""

    def __init__(self, directory):
        self.path = directory / "RUNNING.lock"
        self.stream = None

    def __enter__(self):
        self.stream = self.path.open("a+b")
        self.stream.seek(0, 2)
        if not self.stream.tell():
            self.stream.write(b"0")
            self.stream.flush()
        self.stream.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(self.stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(self.stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self.stream.close()
            raise RuntimeError("Another process owns this output directory")
        return self

    def __exit__(self, *unused):
        self.stream.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(self.stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(self.stream, fcntl.LOCK_UN)
        self.stream.close()


def build_plan(cli):
    """Freeze data, configuration and source before any model evaluation."""
    config_path = cli.config.resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    fm_path = (config_path.parent / config["fm_config"]).resolve()
    fm = json.loads(fm_path.read_text(encoding="utf-8"))
    graph = copy.deepcopy(config["graph"])
    adapter = copy.deepcopy(config["adapter"])
    selection = copy.deepcopy(config["selection"])
    pool = config["evaluation"]["candidate_pool"]
    fm["eval_batch_size"] = config["evaluation"]["batch_size"]
    for key in ("epochs", "batch_size", "eval_batch_size"):
        value = getattr(cli, key)
        if value is not None:
            fm[key] = value
    if cli.graph_epochs is not None:
        graph["epochs"] = cli.graph_epochs
    if cli.adapter_epochs is not None:
        adapter["epochs"] = cli.adapter_epochs
    if cli.graph_weight is not None:
        selection["fm_graph_weight"] = cli.graph_weight
        selection["enhanced_graph_weight"] = cli.graph_weight
    if cli.window_weight is not None:
        selection["window"]["weight"] = cli.window_weight
    if cli.no_adapter:
        selection["fusion_family"] = "FMRec_NFGCL_fusion"
    if cli.smoke:
        cli.protocol = "train_holdout"
        cli.users = cli.users or 8
        cli.max_train = cli.max_train or 20
        fm.update(
            hidden_size=16,
            epochs=2,
            min_epochs=2,
            num_blocks=2,
            last=1,
            max_len=10,
            sample_N=2,
            batch_size=32,
        )
        graph["epochs"], adapter["epochs"] = 2, 2
    fm["min_epochs"] = min(fm["min_epochs"], fm["epochs"])
    validate_config(fm)
    for value in (
        graph["epochs"],
        adapter["epochs"],
        graph["categories"],
        graph["batch_size"],
        pool,
    ):
        if type(value) is not int or value < 1:
            raise ValueError("Positive integer graph configuration required")
    for value in (graph["lr"], adapter["lr"]):
        if not math.isfinite(value) or value <= 0:
            raise ValueError("Positive finite learning rates required")
    for value in (graph["eps"], graph["off_rate"], graph["uniformity"]):
        if not math.isfinite(value) or value < 0:
            raise ValueError("Finite nonnegative graph loss weights required")
    if selection["fusion_family"] not in (
        "FMRec_NFGCL_fusion",
        "GraphFMRec_NFGCL_fusion",
    ):
        raise ValueError("Unknown server fusion family")
    if any(
        not 0 <= selection[key] <= 1
        for key in ("fm_graph_weight", "enhanced_graph_weight")
    ):
        raise ValueError("Fusion weights must be in [0, 1]")
    window = selection["window"]
    if (
        window["signal"] != "probability"
        or window.get("protected_head", 0) != 0
        or window.get("confidence") is not None
        or window["window"] < 1
        or not 0 <= window["weight"] <= 1
    ):
        raise ValueError("Server recipe requires unguarded raw probability")
    if cli.audit_internal and cli.protocol != "train_holdout":
        raise ValueError("Internal audit requires --protocol train_holdout")
    data, source, mapping, details = load_data(cli)
    observed = len(set(itertools.chain.from_iterable(data["train"].values())))
    if not 2 <= graph["categories"] <= observed:
        raise ValueError("Insufficient observed items for requested classes")
    if not 20 < pool <= details["items"]:
        raise ValueError("Candidate pool must exceed20 and fit catalog")
    files = [ROOT / "main.py", *sorted((ROOT / "src").glob("*.py"))]
    plan = {
        "schema": 1,
        "dataset": cli.dataset,
        "source_sha256": digest(source),
        "mapping": mapping,
        "data": details,
        "population": sorted(data["train"]),
        "protocol": cli.protocol,
        "original_validation_used": cli.protocol == "original_validation",
        "original_test_used": False,
        "internal_audit_requested": cli.audit_internal,
        "crop": {
            "users": cli.users,
            "max_train": cli.max_train,
            "holdout_offset": cli.holdout_offset,
            "selection_seed": cli.selection_seed,
        },
        "seeds": cli.seeds,
        "device": cli.device,
        "threads": cli.threads,
        "fm_config": fm,
        "graph": graph,
        "adapter": adapter,
        "selection": selection,
        "candidate_pool": pool,
        "source_sha256s": {
            str(path.relative_to(ROOT)): digest(path) for path in files
        },
        "information_boundary": (
            "offline training-only graph, not a graph rebuilt per prefix; "
            "no original test targets evaluated"
        ),
        "ranking": "full catalog, padding excluded, ascending-ID ties",
        "precision": "FP32; TF32 off; no skipped batches or NaN replacement",
        "torch_version": str(torch.__version__),
        "cuda_runtime": torch.version.cuda,
        "deterministic_algorithms": (
            torch.are_deterministic_algorithms_enabled()
        ),
    }
    return data, plan


def run_seed(data, plan, cli, directory, signature, seed):
    """Train each stage once, resume complete epochs, then freeze scores."""
    directory.mkdir(parents=True, exist_ok=True)
    result_path = directory / "result.json"
    if result_path.exists():
        saved = json.loads(result_path.read_text("utf-8"))
        if saved["signature"] != signature or saved["seed"] != seed:
            raise ValueError("Completed seed signature mismatch")
        return saved
    deadline = (
        time.monotonic() + cli.budget_minutes * 60
        if cli.budget_minutes
        else math.inf
    )
    args = model_args(plan["fm_config"], data, "baseline", seed, cli.device)
    args.dataset = cli.dataset

    def status(stage, **extra):
        atomic_json(
            directory / "progress.json",
            {
                "stage": stage,
                "seed": seed,
                "pid": os.getpid(),
                "training_seconds": training_seconds(directory),
                **extra,
            },
        )

    def pause(stage):
        status("paused", incomplete_stage=stage)
        return {
            "seed": seed,
            "completed": False,
            "incomplete_stage": stage,
            "training_seconds": training_seconds(directory),
            "resume": "rerun the same command with --resume",
        }

    status("baseline_training")
    baseline_result = train_one(
        data,
        args,
        directory / "baseline",
        "torch",
        signature,
        stop_after=cli.stop_after_epochs
        or (1 if math.isfinite(deadline) else None),
    )
    while (
        not baseline_result["completed"]
        and cli.stop_after_epochs is None
        and time.monotonic() < deadline
    ):
        rows = json.loads(
            (directory / "baseline/history.json").read_text("utf-8")
        )
        if time.monotonic() + rows[-1]["seconds"] > deadline:
            break
        baseline_result = train_one(
            data,
            args,
            directory / "baseline",
            "torch",
            signature,
            stop_after=1,
        )
    if not baseline_result["completed"]:
        return pause("baseline")
    gc.collect()
    if cli.device == "cuda":
        torch.cuda.empty_cache()
    graph_config = plan["graph"]
    graph_cli = SimpleNamespace(
        seed=seed,
        device=cli.device,
        dimension=plan["fm_config"]["hidden_size"],
        graph_epochs=graph_config["epochs"],
        hybrid_epochs=plan["adapter"]["epochs"],
        batch_size=graph_config["batch_size"],
        graph_lr=graph_config["lr"],
        adapter_lr=plan["adapter"]["lr"],
        graph_eps=graph_config["eps"],
        off_rate=graph_config["off_rate"],
        uniformity=graph_config["uniformity"],
        positive_aware=graph_config["positive_aware"],
        adapter_checkpoint_policy="ndcg",
        stop_after_epochs=cli.stop_after_epochs,
        graph_evaluator=lambda model: graph_metrics(
            model, data, args.eval_batch_size
        ),
        adapter_evaluator=lambda model: model_metrics(model, data, args),
    )
    if time.monotonic() >= deadline:
        return pause("nfgcl")
    status("graph_training")
    graph, graph_result = train_graph(
        data, graph_cli, directory / "nfgcl", deadline, signature
    )
    if not stage_complete(directory / "nfgcl", graph_cli.graph_epochs, 15):
        return pause("nfgcl")
    baseline = build_model(args)
    baseline.load_state_dict(
        load_checkpoint(directory / "baseline/best.pt")["model_state_dict"]
    )
    baseline.requires_grad_(False).eval()
    with torch.no_grad():
        graph_items = graph.representations()[0][graph.user_count :].cpu()
    adapter, adapter_result = None, None
    if plan["selection"]["fusion_family"] == "GraphFMRec_NFGCL_fusion":
        if time.monotonic() >= deadline:
            return pause("graph_fm")
        status("adapter_training")
        adapter, adapter_result = train_adapter(
            baseline,
            graph_items,
            data,
            args,
            graph_cli,
            directory / "graph_fm",
            deadline,
            signature,
        )
        if not stage_complete(
            directory / "graph_fm", graph_cli.hybrid_epochs, 10
        ):
            return pause("graph_fm")
    counts = Counter(itertools.chain.from_iterable(data["train"].values()))
    item_counts = torch.zeros(len(data["smap"]) + 1)
    for item, count in counts.items():
        item_counts[item] = count
    categories, centers = cluster_categories(
        graph_items, item_counts, graph_config["categories"], seed
    )
    prior = (item_counts @ categories + 1) / (
        item_counts.sum() + graph_config["categories"]
    )
    atomic_save(
        directory / "categories.pt",
        {
            "categories": categories,
            "centers": centers,
            "prior": prior,
            "signature": signature,
        },
    )
    frozen = {
        "signature": signature,
        "selection": plan["selection"],
        "validation_selected_checkpoints": {
            "baseline": baseline_result["best_epoch"],
            "nfgcl": graph_result["best_epoch"],
            "adapter": (
                adapter_result["best_epoch"] if adapter_result else None
            ),
        },
        "hyperparameter_search_performed": False,
    }
    atomic_json(directory / "frozen_selection.json", frozen)
    status("paired_validation")
    validation = evaluate_family(
        baseline,
        adapter,
        graph,
        data,
        args,
        plan["selection"],
        categories,
        prior,
        plan["candidate_pool"],
        directory / "validation_target_ranks.csv",
    )
    atomic_json(directory / "validation.json", validation)
    audit = None
    candidate = validation["metrics"]["Frozen_window"]
    pure = validation["metrics"]["FMRec"]
    gate = (
        candidate["NDCG@20"] > pure["NDCG@20"]
        and candidate["HR@20"] >= pure["HR@20"]
    )
    if cli.audit_internal and gate:
        # load_data generated these targets from train; this path is never
        # reachable for the original_validation protocol.
        status("frozen_training_derived_audit")
        audit = evaluate_family(
            baseline,
            adapter,
            graph,
            data,
            args,
            plan["selection"],
            categories,
            prior,
            plan["candidate_pool"],
            directory / "internal_audit_target_ranks.csv",
            split="test",
        )
    parameters = {
        "fmrec": sum(value.numel() for value in baseline.parameters()),
        "nfgcl": sum(value.numel() for value in graph.parameters()),
        "adapter_trainable": (
            sum(
                value.numel()
                for value in adapter.parameters()
                if value.requires_grad
            )
            if adapter is not None
            else 0
        ),
    }
    result = {
        "seed": seed,
        "completed": True,
        "signature": signature,
        "data": plan["data"],
        "protocol": cli.protocol,
        "validation": validation,
        "internal_audit": audit,
        "development_passed": gate,
        "original_test_evaluated": False,
        "selection_frozen": True,
        "model_parameters": parameters,
        "model_training": {
            "baseline": baseline_result,
            "nfgcl": graph_result,
            "graph_fm": adapter_result,
        },
        "training_seconds": training_seconds(directory),
        "limitations": (
            "fixed cropped-development recipe transferred to server; "
            "extra graph/adapter resources; not an original-test claim"
        ),
    }
    atomic_json(result_path, result)
    status("complete")
    print("SERVER_RESULT", json.dumps(result), flush=True)
    return result


def run(cli):
    """Validate one signed multi-seed run before performing any training."""
    if (
        cli.users < 0
        or cli.max_train < 0
        or cli.holdout_offset < 0
        or cli.threads < 1
        or cli.selection_seed < 0
        or not math.isfinite(cli.budget_minutes)
        or cli.budget_minutes < 0
        or any(seed < 0 for seed in cli.seeds)
        or len(set(cli.seeds)) != len(cli.seeds)
        or (cli.stop_after_epochs is not None and cli.stop_after_epochs < 1)
    ):
        raise ValueError("Invalid population, seed, threads or stop limit")
    torch.set_num_threads(cli.threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if cli.device == "cuda" and not cli.check_only:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable; use --device cpu locally")
    data, plan = build_plan(cli)
    output = cli.output.resolve()
    if output.exists() and any(output.iterdir()) and not cli.resume:
        raise ValueError("Output is not empty; use new output or --resume")
    output.mkdir(parents=True, exist_ok=True)
    with OutputLock(output):
        path = output / "server_protocol.json"
        if path.exists():
            if json.loads(path.read_text("utf-8")) != plan:
                raise ValueError("Data/config/source/device protocol changed")
        atomic_json(path, plan)
        atomic_json(output / "environment.json", environment())
        print("FULL_DATA_AUDIT", json.dumps(plan["data"]), flush=True)
        if cli.check_only:
            return {"checked": True, "training_started": False}
        signatures = hashlib.sha256(
            json.dumps(plan, sort_keys=True).encode()
        ).hexdigest()
        results = []
        for seed in cli.seeds:
            signature = hashlib.sha256(
                (signatures + ":" + str(seed)).encode()
            ).hexdigest()
            try:
                result = run_seed(
                    data, plan, cli, output / f"seed_{seed}", signature, seed
                )
            except Exception as error:
                atomic_json(
                    output / "failure.json",
                    {
                        "seed": seed,
                        "type": type(error).__name__,
                        "error": str(error),
                        "action": "inspect complete-epoch latest checkpoint",
                    },
                )
                raise
            results.append(result)
            if not result["completed"]:
                break
        summary = {
            "completed": len(results) == len(cli.seeds)
            and all(result["completed"] for result in results),
            "seeds": results,
            "original_test_evaluated": False,
            "training_seconds": sum(
                result["training_seconds"] for result in results
            ),
        }
        if summary["completed"]:
            summary["validation_mean"] = {
                name: {
                    key: sum(
                        result["validation"]["metrics"][name][key]
                        for result in results
                    )
                    / len(results)
                    for key in results[0]["validation"]["metrics"][name]
                }
                for name in results[0]["validation"]["metrics"]
            }
        if summary["completed"]:
            summary["validation_std_ddof1"] = {
                name: {
                    key: (
                        statistics.stdev(
                            [
                                result["validation"]["metrics"][name][key]
                                for result in results
                            ]
                        )
                        if len(results) > 1
                        else None
                    )
                    for key in results[0]["validation"]["metrics"][name]
                }
                for name in results[0]["validation"]["metrics"]
            }
        atomic_json(output / "summary.json", summary)
        return summary


def main():
    """Parse the server subcommand; full users and histories are default."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs/server_nfgcl.json"
    )
    parser.add_argument(
        "--dataset",
        default="ml-100k",
        choices=("ml-100k", "amazon_beauty", "steam", "yelp"),
    )
    parser.add_argument(
        "--data_dir", type=Path, default=ROOT / "datasets/data"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--seeds", nargs="+", type=int, default=[1997])
    parser.add_argument("--users", type=int, default=0, help="0 = all users")
    parser.add_argument(
        "--max_train", type=int, default=0, help="0 = all training events"
    )
    parser.add_argument("--holdout_offset", type=int, default=0)
    parser.add_argument("--selection_seed", type=int, default=1997)
    parser.add_argument(
        "--protocol",
        default="original_validation",
        choices=("original_validation", "train_holdout"),
    )
    parser.add_argument("--audit_internal", action="store_true")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--graph_epochs", type=int)
    parser.add_argument("--adapter_epochs", type=int)
    parser.add_argument("--batch_size", type=int)
    parser.add_argument("--eval_batch_size", type=int)
    parser.add_argument("--graph_weight", type=float)
    parser.add_argument("--window_weight", type=float)
    parser.add_argument("--no_adapter", action="store_true")
    parser.add_argument(
        "--budget_minutes",
        type=float,
        default=0,
        help="0 = no time cap; otherwise pause at complete epochs per seed",
    )
    parser.add_argument("--stop_after_epochs", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--check_only", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
