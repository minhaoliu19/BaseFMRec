"""正式全量融合实验：分支训练、验证选择、两阶段流程与冻结后配对测试。

仅重组新增代码；纯 FMRec 的训练与数值检查仍由原 server_train.py 提供。
"""

import argparse
import hashlib
import json
import math
import pickle
import statistics
import time
import traceback
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from full_sequence_data import (
    FullPrefixDataset,
    full_train_loader,
    load_full_dataset,
)
from score_fusion import (
    FrozenScoreFusion,
    LifecycleScoreHead,
    fuse_scores,
    head_kwargs,
    load_frozen_baseline,
)
from server_train import (
    ROOT,
    atomic_json,
    atomic_save,
    check_optimizer_state,
    cpu_model_state,
    cuda_runtime_settings,
    digest,
    environment,
    finite_or_raise,
    load_checkpoint,
    model_args,
    restore_committed_best,
    restore_rng,
    rng_state,
    seed_all,
    shared_hash,
    train_one,
    validate_config,
    validate_data,
)
from stable_optimizer import CPUAdam
from trainer import hrs_and_ndcgs_k
from utils import TestDataset, ValDataset, lifecycle_collate

# Data_Train / TrainDataset 的旧展开实现保留在 utils.py，此入口不再调用。

HEAD_KEYS = (
    "num_interests",
    "promote",
    "degrade_gap",
    "routing_temperature",
    "match_temperature",
    "candidate_chunk",
)
METRICS = [f"{name}@{k}" for name in ("HR", "NDCG") for k in (5, 10, 20)]


def validate_fusion_config(config):
    """检查融合配置的类型、取值范围及状态机选项。"""
    expected = set(
        json.loads(
            (ROOT / "configs/score_fusion_server.json").read_text(
                encoding="utf-8"
            )
        )
    )
    optional = {"lifecycle_version", "lifecycle_options"}
    expected -= optional
    for key in (
        "lr",
        "train_alpha",
        "degrade_gap",
        "routing_temperature",
        "match_temperature",
        "grad_clip_norm",
    ):
        value = config.get(key)
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
        ):
            raise ValueError(key + " must be a finite number")
    if not expected <= set(config) or set(config) - expected - optional:
        raise ValueError(
            "Fusion config keys mismatch: " + str(set(config) ^ expected)
        )
    version = config.get("lifecycle_version", "adaptive_v2")
    if version != "adaptive_v2" or not isinstance(
        config.get("lifecycle_options", {}), dict
    ):
        raise ValueError("Invalid lifecycle version/options")
    if any(
        type(config[k]) is not int or config[k] < 1
        for k in (
            "epochs",
            "patience",
            "batch_size",
            "candidate_chunk",
            "num_interests",
        )
    ):
        raise ValueError(
            "Positive integer training and head dimensions required"
        )
    if (
        config["num_interests"] < 2
        or config["lr"] <= 0
        or config["grad_clip_norm"] <= 0
    ):
        raise ValueError("Invalid interest count, lr or clipping norm")
    if not isinstance(config["confidence_gate"], bool):
        raise ValueError("confidence_gate must be a JSON boolean")
    if not 0 < config["train_alpha"] <= 1:
        raise ValueError(
            "train_alpha must be positive so the score head receives gradients"
        )
    grid = config["alpha_grid"]
    if (
        not grid
        or grid != sorted(set(grid))
        or grid[0] != 0
        or any(not 0 <= x <= 1 for x in grid)
    ):
        raise ValueError(
            "alpha_grid must be sorted, distinct, in [0,1] and include zero"
        )
    numeric = [
        v
        for v in config.values()
        if isinstance(v, (int, float)) and not isinstance(v, bool)
    ]
    numeric += list(config["promote"]) + grid
    if not all(math.isfinite(v) for v in numeric):
        raise ValueError("Non-finite configuration")
    if not (
        len(config["promote"]) == 3
        and 1
        < config["promote"][0]
        < config["promote"][1]
        < config["promote"][2]
    ):
        raise ValueError("Ordered promotion thresholds required")
    if config["degrade_gap"] < 1:
        raise ValueError("Degradation patience must be >=1")
    if min(config["routing_temperature"], config["match_temperature"]) <= 0:
        raise ValueError("Invalid temperature or memory floor")
    if version == "adaptive_v2":
        from score_fusion import AdaptiveLifecycle

        # Avoid changing caller RNG during configuration validation.
        with torch.random.fork_rng(devices=[]):
            AdaptiveLifecycle(
                4,
                config["num_interests"],
                config["promote"],
                config["degrade_gap"],
                config["routing_temperature"],
                options=config.get("lifecycle_options", {}),
            )
    config["alpha_grid"] = [float(a) for a in grid]


def make_loaders(data, args, config):
    # 只为新分支读取完整已观察前缀，基线本身仍为 interest_lifecycle=0。
    # 原写法：Data_Train 展开全部前缀后再构造 TrainDataset；计算内容未变。
    # 正式版按需读取同样的全部样本，避免 Beauty/Steam/Yelp 上的重复切片内存。
    """构造完整训练前缀和验证历史的数据加载器。"""
    train = FullPrefixDataset(data["train"], args.max_len, history=True)
    val = ValDataset(data["train"], data["val"], args.max_len, lifecycle=True)
    common = dict(
        num_workers=0,
        pin_memory=args.device == "cuda",
        collate_fn=lifecycle_collate,
    )
    return (
        DataLoader(
            train, batch_size=config["batch_size"], shuffle=True, **common
        ),
        DataLoader(
            val, batch_size=args.eval_batch_size, shuffle=False, **common
        ),
    )


def evaluate_grid(model, loader, args, alphas):
    """共享同一批基线分数，评估各融合权重并恢复调用前随机状态。"""
    previous, was_training = rng_state(), model.training
    try:
        # 所有 alpha 使用同一批基线分数；各 epoch 使用同一评估随机流。
        seed_all(args.random_seed + 10000)
        model.eval()
        sums = {str(a): {key: 0.0 for key in METRICS} for a in alphas}
        seen = 0
        with torch.no_grad():
            for tokens, labels, history in loader:
                tokens, labels, history = [
                    x.to(args.device) for x in (tokens, labels, history)
                ]
                base = model.baseline_scores(tokens)
                lifecycle, confidence = model.lifecycle_scores(history)
                for alpha in alphas:
                    scores = fuse_scores(
                        base,
                        lifecycle,
                        alpha,
                        confidence if model.confidence_gate else None,
                    )
                    values = hrs_and_ndcgs_k(scores, labels, [5, 10, 20])
                    for key, value in values.items():
                        sums[str(alpha)][key] += value * len(labels)
                seen += len(labels)
        if seen != len(loader.dataset) or seen == 0:
            raise RuntimeError("Incomplete or empty evaluation")
        return {
            alpha: {key: value / seen * 100 for key, value in values.items()}
            for alpha, values in sums.items()
        }
    finally:
        model.train(was_training)
        restore_rng(previous)


def train_epoch(model, loader, optimizer, args, config, directory, epoch):
    """仅更新兴趣分支，检查数值有限性和完整 epoch 的样本覆盖。"""
    model.train()
    total, seen = 0.0, 0
    state_counts = torch.zeros(5, dtype=torch.long)
    confidence_sum = 0.0
    activity_sum, activity_slots = 0.0, 0
    transition_counts = dict(
        fresh_upgrades=0, recovery_upgrades=0, demotions=0
    )
    trainable = [p for p in model.head.parameters() if p.requires_grad]
    for index, (tokens, labels, history) in enumerate(loader):
        tokens, labels, history = [
            x.to(args.device) for x in (tokens, labels, history)
        ]
        optimizer.zero_grad(set_to_none=True)
        # 推理型基线分数，始终无梯度；标签只用于下方 CE，不进入历史或 FMRec 条件。
        scores = model(tokens, history, config["train_alpha"])
        stats = model.head.lifecycle.last_stats
        state_counts += torch.bincount(
            stats["states"].reshape(-1).cpu(), minlength=5
        )
        confidence_sum += float(stats["context_confidence"].sum())
        if "activity" in stats:
            activity_sum += float(stats["activity"].sum())
            activity_slots += stats["activity"].numel()
            for key in transition_counts:
                transition_counts[key] += int(stats[key].sum())
        loss = F.cross_entropy(scores, labels.squeeze(-1))
        if not torch.isfinite(loss):
            raise FloatingPointError(
                "Non-finite fusion loss; no batch skipped"
            )
        loss.backward()
        finite_or_raise(
            [(n, p.grad) for n, p in model.head.named_parameters()],
            "Non-finite head gradient",
        )
        if any(p.grad is not None for p in model.baseline.parameters()):
            raise RuntimeError("Frozen FMRec unexpectedly received gradients")
        torch.nn.utils.clip_grad_norm_(
            trainable, config["grad_clip_norm"], error_if_nonfinite=True
        )
        check_optimizer_state(optimizer, "Before head update")
        optimizer.step()
        check_optimizer_state(optimizer, "After head update")
        finite_or_raise(
            list(model.head.named_parameters()), "Non-finite head parameter"
        )
        total += float(loss.detach()) * len(labels)
        seen += len(labels)
        atomic_json(
            directory / "status.json",
            dict(
                state="training_score_head",
                epoch=epoch,
                batch=index + 1,
                batches=len(loader),
                baseline_frozen=True,
            ),
        )
        if index % 20 == 0 or index + 1 == len(loader):
            print(
                f"FUSION epoch={epoch} batch={index+1}/{len(loader)} "
                f"CE={float(loss.detach()):.5f}",
                flush=True,
            )
    if seen != len(loader.dataset):
        raise RuntimeError("Incomplete training epoch")
    diagnostics = dict(
        interest_slot_counts_over_training_prefixes={
            f"S{s}": int(state_counts[s]) for s in range(5)
        },
        mean_training_confidence=confidence_sum / seen,
    )
    if activity_slots:
        diagnostics.update(
            mean_activity_over_training_prefixes=activity_sum / activity_slots,
            replay_transition_counts_over_training_prefixes=transition_counts,
        )
    return total / seen, seen, diagnostics


def run_experiment(
    model,
    data,
    args,
    config,
    directory,
    signature,
    baseline_path,
    stop_after=None,
    evaluate_test=False,
):
    """训练或恢复评分分支，仅按验证指标选择权重和检查点。"""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    train_loader, val_loader = make_loaders(data, args, config)
    frozen_hash = shared_hash(model.baseline)
    trainable = [p for p in model.head.parameters() if p.requires_grad]
    backend = getattr(args, "optimizer_backend", "torch")
    optimizer = (
        CPUAdam(trainable, lr=config["lr"], clip_value=0.0)
        if backend == "cpu"
        else torch.optim.Adam(trainable, lr=config["lr"], foreach=False)
    )
    latest = directory / "latest.pt"
    history, first, bad = [], 0, 0
    if latest.exists():
        saved = load_checkpoint(latest)
        if (
            saved["signature"] != signature
            or saved["baseline_model_sha256"] != frozen_hash
        ):
            raise ValueError(
                "Resume config/source/baseline mismatch; use another output"
            )
        model.head.load_state_dict(saved["head_state_dict"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        history, first, bad = (
            saved["history"],
            saved["next_epoch"],
            saved["bad_epochs"],
        )
        baseline_validation = saved["baseline_validation"]
        restore_rng(saved["rng"])
        best_saved = restore_committed_best(directory, saved, signature)
        if best_saved["baseline_model_sha256"] != frozen_hash:
            raise ValueError("Committed head selection uses another baseline")
        atomic_json(directory / "history.json", history)
    else:
        # epoch=0、alpha=0 是合法退回项；没有证据优于基线就不宣称提升。
        baseline_validation = evaluate_grid(model, val_loader, args, [0.0])[
            "0.0"
        ]
        best_saved = dict(
            head_state_dict=cpu_model_state(model.head),
            epoch=0,
            alpha=0.0,
            validation=baseline_validation,
            signature=signature,
            baseline_checkpoint=str(baseline_path),
            baseline_model_sha256=frozen_hash,
            config=config,
            args=dict(vars(args)),
        )
        atomic_save(directory / "best.pt", best_saved)
    if best_saved["signature"] != signature:
        raise ValueError("Best checkpoint protocol mismatch")
    best = best_saved["validation"]["NDCG@20"]
    completed_now = 0
    for epoch in range(first, config["epochs"]):
        if bad >= config["patience"] or (
            stop_after is not None and completed_now >= stop_after
        ):
            break
        started = time.monotonic()
        loss, count, diagnostics = train_epoch(
            model, train_loader, optimizer, args, config, directory, epoch + 1
        )
        if shared_hash(model.baseline) != frozen_hash:
            raise RuntimeError(
                "FMRec weights changed during score-head training"
            )
        grid = evaluate_grid(model, val_loader, args, config["alpha_grid"])
        if grid["0.0"] != baseline_validation:
            raise RuntimeError(
                "Paired baseline validation changed unexpectedly"
            )
        # 网格有序，指标相同时优先较小 alpha；跨 epoch 相同指标保留首次最优。
        selected = max(
            config["alpha_grid"], key=lambda a: grid[str(a)]["NDCG@20"]
        )
        metrics = grid[str(selected)]
        if metrics["NDCG@20"] > best:
            best, bad = metrics["NDCG@20"], 0
            best_saved = dict(
                head_state_dict=cpu_model_state(model.head),
                epoch=epoch + 1,
                alpha=selected,
                validation=metrics,
                signature=signature,
                baseline_checkpoint=str(baseline_path),
                baseline_model_sha256=frozen_hash,
                config=config,
                args=dict(vars(args)),
            )
            atomic_save(directory / "best.pt", best_saved)
        else:
            bad += 1
        history.append(
            dict(
                epoch=epoch + 1,
                loss=loss,
                train_examples=count,
                seconds=time.monotonic() - started,
                alpha_grid_validation=grid,
                epoch_best_alpha=selected,
                baseline_frozen=True,
                lifecycle_training=diagnostics,
                lifecycle_last_validation_batch=model.head.lifecycle.summary(),
            )
        )
        atomic_save(
            latest,
            dict(
                signature=signature,
                baseline_model_sha256=frozen_hash,
                head_state_dict=model.head.state_dict(),
                optimizer=optimizer.state_dict(),
                rng=rng_state(),
                history=history,
                next_epoch=epoch + 1,
                bad_epochs=bad,
                baseline_validation=baseline_validation,
                best_checkpoint=best_saved,
            ),
        )
        atomic_json(directory / "history.json", history)
        print(
            "VALIDATION",
            json.dumps(dict(epoch=epoch + 1, alpha=selected, metrics=metrics)),
            flush=True,
        )
        completed_now += 1
    completed = len(history) >= config["epochs"] or bad >= config["patience"]
    winner = load_checkpoint(directory / "best.pt")
    result = dict(
        completed=completed,
        epochs_completed=len(history),
        baseline_validation=baseline_validation,
        validation=winner["validation"],
        selected_alpha=winner["alpha"],
        best_epoch=winner["epoch"],
        validation_difference_percentage_points={
            k: winner["validation"][k] - baseline_validation[k]
            for k in METRICS
        },
        baseline_weights_unchanged=shared_hash(model.baseline) == frozen_hash,
        metric_units="percent",
        scope="all supplied training prefixes; full catalog",
    )
    atomic_json(directory / "comparison_validation.json", result)
    atomic_json(
        directory / "status.json",
        dict(
            state="completed" if completed else "stopped_at_epoch_boundary",
            epochs_completed=len(history),
        ),
    )
    if completed:
        # 固定 alpha 和模型之后，才允许读取测试分割构造测试 loader。
        frozen = dict(
            signature=signature,
            best_sha256=digest(directory / "best.pt"),
            baseline_model_sha256=frozen_hash,
            alpha=winner["alpha"],
            epoch=winner["epoch"],
        )
        atomic_json(directory / "frozen_selection.json", frozen)
        if evaluate_test:
            cached = directory / "comparison_test.json"
            if cached.exists():
                previous = json.loads(cached.read_text(encoding="utf-8"))
                if previous["frozen_selection"] != frozen:
                    raise ValueError(
                        "Existing test result belongs to "
                        "another frozen selection"
                    )
            else:
                model.head.load_state_dict(
                    winner["head_state_dict"], strict=True
                )
                test_data = TestDataset(
                    data["train"],
                    data["val"],
                    data["test"],
                    args.max_len,
                    lifecycle=True,
                )
                loader = DataLoader(
                    test_data,
                    batch_size=args.eval_batch_size,
                    shuffle=False,
                    num_workers=0,
                    collate_fn=lifecycle_collate,
                )
                alphas = sorted({0.0, winner["alpha"]})
                test_grid = evaluate_grid(model, loader, args, alphas)
                base, fused = test_grid["0.0"], test_grid[str(winner["alpha"])]
                atomic_json(
                    cached,
                    dict(
                        frozen_selection=frozen,
                        baseline=base,
                        fusion=fused,
                        difference_percentage_points={
                            k: fused[k] - base[k] for k in METRICS
                        },
                        metric_units="percent",
                        note=(
                            "Same frozen FMRec scores for both "
                            "arms; test never used to select alpha/head."
                        ),
                    ),
                )
    return result


# ---- 全量两阶段实验流程与命令行入口 ----


RUNTIME_FILES = (
    "src/main.py",
    "src/server_score_fusion.py",
    "src/full_sequence_data.py",
    "src/score_fusion.py",
    "src/server_train.py",
    "src/fmrec.py",
    "src/model.py",
    "src/trainer.py",
    "src/utils.py",
    "src/stable_optimizer.py",
)


def load_dataset_fusion_config(
    dataset, path=None, *, promote=None, degrade_gap=None, recovery_ratio=None
):
    """Resolve dataset defaults, an explicit config, then CLI overrides.

    These are initial values, not validation-tuned optima. Continuous lifecycle
    parameters continue to learn via the existing surrogate-gradient mechanism.
    """
    if dataset not in ("ml-100k", "amazon_beauty", "steam", "yelp"):
        raise ValueError("Unsupported dataset profile: " + str(dataset))
    source = (
        Path(path)
        if path is not None
        else ROOT / "configs" / f"score_fusion_{dataset}.json"
    )
    config = json.loads(source.read_text(encoding="utf-8"))
    if promote is not None:
        config["promote"] = list(promote)
    if degrade_gap is not None:
        config["degrade_gap"] = degrade_gap
    if recovery_ratio is not None:
        config.setdefault("lifecycle_options", {})[
            "recovery_ratio"
        ] = recovery_ratio
    validate_fusion_config(config)
    return config, source.resolve()


def audit_dataset(data, dataset, require_reference=False):
    """核对用户、目录、全部训练前缀和留出目标的数量。"""
    details = validate_data(data)
    train_interactions = sum(map(len, data["train"].values()))
    details.update(
        dataset=dataset,
        train_interactions=train_interactions,
        validation_targets=sum(map(len, data["val"].values())),
        test_targets=sum(map(len, data["test"].values())),
        candidate_items=details["items"],
        scope="all users; all eligible training prefixes; full catalog",
        first_event_policy=(
            "First training event is history; all later training "
            "events are targets."
        ),
        holdout_policy=(
            "Validation and test targets are not inserted into " "training."
        ),
    )
    details["total_interactions"] = (
        train_interactions
        + details["validation_targets"]
        + details["test_targets"]
    )
    if require_reference and dataset == "ml-100k":
        if (
            details["users"],
            details["items"],
            details["total_interactions"],
        ) != (943, 1682, 100000):
            raise ValueError(
                "Expected complete ML-100K: 943 users, 1682 "
                "items, 100000 interactions; subset file rejected"
            )
    return details


def verify_epoch_coverage(directory, expected):
    """核对已保存的训练记录是否覆盖全部合格训练前缀。"""
    rows = json.loads(
        (Path(directory) / "history.json").read_text(encoding="utf-8")
    )
    if not rows or any(row.get("train_examples") != expected for row in rows):
        raise RuntimeError("Incomplete dataset coverage in " + str(directory))
    return dict(
        epochs=len(rows), examples_per_epoch=expected, all_epochs_complete=True
    )


def stage_signature(signature, seed, stage, baseline_hash=""):
    """为指定随机种子和训练阶段生成独立的恢复签名。"""
    return hashlib.sha256(
        f"{signature}/{seed}/{stage}/{baseline_hash}".encode()
    ).hexdigest()


def make_fusion(data, checkpoint, dataset, device, seed, config):
    """加载全量纯基线并初始化独立评分分支。"""
    baseline, args, _ = load_frozen_baseline(
        checkpoint, device, data, dataset, require_full_data=True
    )
    args.random_seed = seed
    seed_all(seed + 33)
    head = LifecycleScoreHead(args.hidden_size, **head_kwargs(config)).to(
        device
    )
    seed_all(seed)
    return FrozenScoreFusion(baseline, head, config["confidence_gate"]), args


def aggregate_tests(rows):
    """汇总不同随机种子的配对指标均值和标准差。"""
    return {
        arm: {
            key: dict(
                mean=statistics.mean(row[arm][key] for row in rows),
                std=(
                    statistics.stdev(row[arm][key] for row in rows)
                    if len(rows) > 1
                    else None
                ),
                n=len(rows),
            )
            for key in METRICS
        }
        for arm in ("baseline", "fusion")
    }


def run_pipeline(
    data,
    baseline_config,
    fusion_config,
    output,
    seeds,
    device="cuda",
    dataset="ml-100k",
    backend="torch",
    threads=8,
    evaluate_test=False,
    stop_after_epochs=None,
    data_sha256=None,
    item_id_mapping=None,
):
    """默认完整两阶段；stop_after 只允许在完整 epoch 后暂停，不减少数据。"""
    validate_config(baseline_config)
    validate_fusion_config(fusion_config)
    details = dict(
        audit_dataset(data, dataset),
        item_id_mapping=item_id_mapping or dict(item_id_offset_from_source=0),
    )
    if not seeds or len(set(seeds)) != len(seeds) or threads < 1:
        raise ValueError("Distinct seeds and positive thread count required")
    if stop_after_epochs is not None and stop_after_epochs < 1:
        raise ValueError("Positive stop_after_epochs required")
    if backend not in ("torch", "cpu"):
        raise ValueError("Unsupported optimizer backend")
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    protocol = dict(
        cuda_runtime_settings=cuda_runtime_settings(),
        method="full-data independent lifecycle score fusion",
        dataset=dataset,
        dataset_sha256=data_sha256
        or hashlib.sha256(pickle.dumps(data)).hexdigest(),
        dataset_details=details,
        item_id_mapping=item_id_mapping or dict(item_id_offset_from_source=0),
        baseline_config=baseline_config,
        fusion_config=fusion_config,
        seeds=list(seeds),
        device=device,
        optimizer_backend=backend,
        threads=threads,
        torch=str(torch.__version__),
        precision="FP32; TF32 off; strict deterministic algorithms",
        scope=(
            "full dataset; lazy exhaustive prefixes; no "
            "user/prefix subsampling"
        ),
        inactive_paths=[
            "old lifecycle condition injection",
            "quick screening",
            "local tuning",
            "cached subset ablations",
        ],
        selection=(
            "validation NDCG@20; all seeds frozen before any "
            "test; zero-alpha fallback"
        ),
        source_sha256={name: digest(ROOT / name) for name in RUNTIME_FILES},
    )
    path = output / "protocol.json"
    if (
        path.exists()
        and json.loads(path.read_text(encoding="utf-8")) != protocol
    ):
        raise ValueError(
            "Output belongs to different data/config/source; "
            "use another output directory"
        )
    atomic_json(path, protocol)
    atomic_json(output / "data_audit.json", details)
    atomic_json(output / "environment.json", environment())
    signature = hashlib.sha256(
        json.dumps(protocol, sort_keys=True).encode()
    ).hexdigest()
    completed = []
    for seed in seeds:
        base_dir = output / f"seed_{seed}" / "baseline"
        head_dir = output / f"seed_{seed}" / "fusion"
        base_sig = stage_signature(signature, seed, "baseline")
        atomic_json(
            output / "status.json",
            dict(
                state="training_full_baseline",
                seed=seed,
                scope=details["scope"],
            ),
        )
        result_file = base_dir / "training_result.json"
        base_result = (
            json.loads(result_file.read_text(encoding="utf-8"))
            if result_file.exists()
            else None
        )
        if base_result is not None and base_result["signature"] != base_sig:
            raise ValueError("Baseline checkpoint signature mismatch")
        if base_result is None or not base_result["completed"]:
            args = model_args(baseline_config, data, "baseline", seed, device)
            args.dataset = dataset
            args.item_id_offset_from_source = protocol["item_id_mapping"][
                "item_id_offset_from_source"
            ]
            loader = full_train_loader(data, args, history=False)
            if (
                len(loader.dataset) != details["train_examples"]
                or loader.drop_last
            ):
                raise RuntimeError("Baseline loader is not exhaustive")
            base_result = train_one(
                data,
                args,
                base_dir,
                backend,
                base_sig,
                stop_after_epochs,
                train_loader=loader,
            )
        if not base_result["completed"]:
            atomic_json(
                output / "status.json",
                dict(state="stopped_at_complete_baseline_epoch", seed=seed),
            )
            return dict(completed=False, test_evaluated=False)
        if digest(base_dir / "best.pt") != base_result["best_sha256"]:
            raise ValueError("Frozen baseline checkpoint changed")
        base_coverage = verify_epoch_coverage(
            base_dir, details["train_examples"]
        )
        model, args = make_fusion(
            data, base_dir / "best.pt", dataset, device, seed, fusion_config
        )
        head_sig = stage_signature(
            signature, seed, "fusion", shared_hash(model.baseline)
        )
        atomic_json(
            output / "status.json",
            dict(state="training_full_fusion_head", seed=seed),
        )
        result_file = head_dir / "comparison_validation.json"
        head_result = (
            json.loads(result_file.read_text(encoding="utf-8"))
            if result_file.exists()
            else None
        )
        if head_result is None or not head_result["completed"]:
            head_result = run_experiment(
                model,
                data,
                args,
                fusion_config,
                head_dir,
                head_sig,
                base_dir / "best.pt",
                stop_after=stop_after_epochs,
                evaluate_test=False,
            )
        if not head_result["completed"]:
            atomic_json(
                output / "status.json",
                dict(state="stopped_at_complete_fusion_epoch", seed=seed),
            )
            return dict(completed=False, test_evaluated=False)
        selected = load_checkpoint(head_dir / "best.pt")
        frozen_head = json.loads(
            (head_dir / "frozen_selection.json").read_text(encoding="utf-8")
        )
        if selected["signature"] != head_sig or frozen_head[
            "best_sha256"
        ] != digest(head_dir / "best.pt"):
            raise ValueError("Fusion selection changed")
        if any(
            abs(
                head_result["baseline_validation"][key]
                - base_result["validation"][key]
            )
            > 1e-5
            for key in METRICS
        ):
            raise RuntimeError(
                "Baseline validation failed to reproduce in fusion stage"
            )
        head_coverage = verify_epoch_coverage(
            head_dir, details["train_examples"]
        )
        completed.append(
            dict(
                seed=seed,
                baseline_checkpoint=str(base_dir / "best.pt"),
                baseline_sha256=digest(base_dir / "best.pt"),
                fusion_checkpoint=str(head_dir / "best.pt"),
                fusion_sha256=digest(head_dir / "best.pt"),
                fusion_signature=head_sig,
                alpha=selected["alpha"],
                baseline_validation=base_result["validation"],
                fusion_validation=selected["validation"],
                baseline_coverage=base_coverage,
                fusion_coverage=head_coverage,
            )
        )
        del model
    # 全部 seed 完成验证选择后再开放测试，防止先看某组测试再改后续组。
    atomic_json(output / "frozen_selection_all_seeds.json", completed)
    atomic_json(
        output / "comparison_validation.json",
        dict(results=completed, metric_units="percent", full_data=True),
    )
    if evaluate_test:
        test_rows = []
        for row in completed:
            seed = row["seed"]
            head_dir = output / f"seed_{seed}" / "fusion"
            model, args = make_fusion(
                data,
                row["baseline_checkpoint"],
                dataset,
                device,
                seed,
                fusion_config,
            )
            run_experiment(
                model,
                data,
                args,
                fusion_config,
                head_dir,
                row["fusion_signature"],
                Path(row["baseline_checkpoint"]),
                evaluate_test=True,
            )
            test = json.loads(
                (head_dir / "comparison_test.json").read_text(encoding="utf-8")
            )
            test_rows.append(
                dict(
                    seed=seed,
                    alpha=row["alpha"],
                    baseline=test["baseline"],
                    fusion=test["fusion"],
                    difference_percentage_points=test[
                        "difference_percentage_points"
                    ],
                )
            )
            del model
        atomic_json(
            output / "comparison_test.json",
            dict(
                results=test_rows,
                summary=aggregate_tests(test_rows),
                metric_units="percent",
                full_data=True,
                note=(
                    "Same frozen FMRec predictions within each "
                    "pair; all selections frozen before test."
                ),
            ),
        )
    result = dict(
        completed=True,
        test_evaluated=evaluate_test,
        seeds=list(seeds),
        dataset=details,
        full_data=True,
        coverage_verified=True,
    )
    atomic_json(output / "pipeline_result.json", result)
    atomic_json(
        output / "status.json",
        dict(state="completed", test_evaluated=evaluate_test),
    )
    return result


def main():
    """解析融合实验命令，加载配置并启动两阶段流程。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        choices=["ml-100k", "amazon_beauty", "steam", "yelp"],
        default="ml-100k",
    )
    parser.add_argument(
        "--data_dir", type=Path, default=ROOT / "datasets/data"
    )
    parser.add_argument(
        "--baseline_config",
        type=Path,
        default=ROOT / "configs/server_native128.json",
    )
    parser.add_argument(
        "--fusion_config",
        type=Path,
        help=(
            "Explicit complete config; otherwise select "
            "configs/score_fusion_<dataset>.json"
        ),
    )
    parser.add_argument(
        "--promote",
        type=float,
        nargs=3,
        metavar=("S1_S2", "S2_S3", "S3_S4"),
        help=(
            "Override the three initial promotion evidence "
            "thresholds; they remain learnable"
        ),
    )
    parser.add_argument(
        "--degrade_gap",
        type=float,
        help="Override initial low-activity patience; remains learnable",
    )
    parser.add_argument(
        "--recovery_ratio",
        type=float,
        help=(
            "Override initial recovery/promotion evidence ratio "
            "in (0,1); remains learnable"
        ),
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[1997])
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument(
        "--optimizer_backend", choices=["torch", "cpu"], default="torch"
    )
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--evaluate_test", action="store_true")
    parser.add_argument("--check_data", action="store_true")
    parser.add_argument(
        "--stop_after_epochs",
        type=int,
        help="Administrative pause after complete epochs; no data subsampling",
    )
    cli = parser.parse_args()
    source = cli.data_dir.resolve() / cli.dataset / "dataset.pkl"
    data, item_mapping = load_full_dataset(source)
    baseline = json.loads(cli.baseline_config.read_text(encoding="utf-8"))
    fusion, fusion_source = load_dataset_fusion_config(
        cli.dataset,
        cli.fusion_config,
        promote=cli.promote,
        degrade_gap=cli.degrade_gap,
        recovery_ratio=cli.recovery_ratio,
    )
    validate_config(baseline)
    validate_fusion_config(fusion)
    audit = dict(
        audit_dataset(data, cli.dataset, require_reference=True),
        item_id_mapping=item_mapping,
    )
    cli.output.mkdir(parents=True, exist_ok=True)
    if cli.check_data:
        atomic_json(
            cli.output / "data_audit.json",
            dict(
                audit,
                dataset_sha256=digest(source),
                baseline_hidden_size=baseline["hidden_size"],
                baseline_max_epochs=baseline["epochs"],
                fusion_max_epochs=fusion["epochs"],
                fusion_config_source=str(fusion_source),
                fusion_initial_config=fusion,
                training_started=False,
            ),
        )
        print(json.dumps(audit, ensure_ascii=False, indent=2))
        return
    if cli.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA unavailable; setup server environment or "
            "explicitly choose --device cpu"
        )
    torch.set_num_threads(cli.threads)
    torch.set_default_dtype(torch.float32)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    print(
        "FUSION INITIAL CONFIG",
        json.dumps(
            dict(
                source=str(fusion_source),
                promote=fusion["promote"],
                degrade_gap=fusion["degrade_gap"],
                lifecycle_options=fusion.get("lifecycle_options", {}),
                note=(
                    "Untuned initialization; continuous "
                    "lifecycle parameters learn during stage two"
                ),
            )
        ),
        flush=True,
    )
    print("FULL DATA AUDIT", json.dumps(audit), flush=True)
    try:
        result = run_pipeline(
            data,
            baseline,
            fusion,
            cli.output,
            cli.seeds,
            cli.device,
            cli.dataset,
            cli.optimizer_backend,
            cli.threads,
            cli.evaluate_test,
            cli.stop_after_epochs,
            digest(source),
            item_mapping,
        )
        print("FULL PIPELINE", json.dumps(result), flush=True)
    except BaseException:
        atomic_json(
            cli.output / "pipeline_failure.json",
            dict(
                error=traceback.format_exc(),
                note=(
                    "No batch skipped/replaced; restart "
                    "identical command to resume last complete epoch."
                ),
            ),
        )
        raise


if __name__ == "__main__":
    main()
