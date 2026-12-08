"""Unified entry: best (default), baseline, or legacy fusion on CPU.

This entry does not search hyperparameters or use original held-out targets.
Internal audit numbers remain exploratory, including historical reproductions.
"""

import argparse
import copy
import datetime
import hashlib
import json
import math
import pickle
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

PROJECT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT / "src"))
sys.path.insert(0, str(PROJECT / "tools"))

# Route server commands before importing the CPU research driver.
if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "server":
    sys.argv.pop(1)
    sys.argv[0] = str(PROJECT / "src/server_experiment.py")
    runpy.run_path(sys.argv[0], run_name="__main__")
    raise SystemExit(0)

# Preserve legacy CUDA environment setup before importing torch modules.
if (
    __name__ == "__main__"
    and len(sys.argv) > 1
    and sys.argv[1] in ("baseline", "fusion")
):
    sys.argv[0] = str(PROJECT / "src/main.py")
    runpy.run_path(sys.argv[0], run_name="__main__")
    raise SystemExit(0)

from full_sequence_data import load_full_dataset  # noqa: E402
from nfgcl_fmrec import training_development_split  # noqa: E402
from server_train import atomic_json, digest, validate_data  # noqa: E402
from verify_window_seed import execute  # noqa: E402


def prepare(cli):
    """Build a signed training-only reference without fitting any model."""
    config_path = cli.config.resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    crop = copy.deepcopy(config["crop"])
    for key in ("users", "max_train", "holdout_offset", "selection_seed"):
        value = getattr(cli, key)
        if value is not None:
            crop[key] = value
    if cli.smoke and cli.users is None:
        crop["users"] = 8
    if (
        crop["users"] < 2
        or crop["max_train"] < 4
        or crop["holdout_offset"] < 0
        or crop["max_train"] - crop["holdout_offset"] < 4
        or crop["selection_seed"] < 0
        or cli.seed < 0
        or cli.threads < 1
        or not math.isfinite(cli.budget_minutes)
        or cli.budget_minutes <= 0
    ):
        raise ValueError("Invalid crop, seed, threads or training budget")
    selection = config["selection"]
    if (
        selection["fusion_family"] != "GraphFMRec_NFGCL_fusion"
        or selection["enhanced_graph_weight"] != 0.05
        or selection["window"]
        != {
            "window": 10,
            "weight": 0.75,
            "signal": "probability",
            "preserve_margins": True,
            "protected_head": 0,
        }
        or config["graph_args"]["categories"] != 8
        or config["graph_args"]["pool"] != 100
    ):
        raise ValueError("This entry requires the frozen best-window recipe")
    source = cli.data_dir.resolve() / "ml-100k/dataset.pkl"
    if digest(source) != config["original_source_sha256"]:
        raise ValueError("Original ML-100K source differs from the recipe")
    original, _ = load_full_dataset(source)
    histories = {
        user: list(sequence[-crop["max_train"] :])
        for user, sequence in original["train"].items()
    }
    if crop["holdout_offset"]:
        histories = {
            user: sequence[: -crop["holdout_offset"]]
            for user, sequence in histories.items()
        }
    data = training_development_split(
        histories,
        original["smap"],
        crop["users"],
        crop["max_train"],
        crop["selection_seed"],
    )
    details = validate_data(data)
    request = {
        "config_sha256": digest(config_path),
        "launcher_sha256": digest(Path(__file__)),
        "source_sha256": digest(source),
        "crop": crop,
        "model_seed": cli.seed,
        "budget_minutes": cli.budget_minutes,
        "threads": cli.threads,
        "smoke": cli.smoke,
        "original_validation_used": False,
        "original_test_used": False,
        "evidence_role": config["evidence_role"],
    }
    output = cli.output.resolve()
    marker = output / "launch_request.json"
    if output.exists() and any(output.iterdir()):
        if not cli.resume:
            raise ValueError("Output is not empty; use a new path or --resume")
        if (
            not marker.is_file()
            or json.loads(marker.read_text(encoding="utf-8")) != request
        ):
            raise ValueError("Resume data/config/source/request mismatch")
    output.mkdir(parents=True, exist_ok=True)
    atomic_json(marker, request)
    reference = output / "frozen_reference"
    folder = reference / "derived_data/ml-100k"
    folder.mkdir(parents=True, exist_ok=True)
    dataset_path = folder / "dataset.pkl"
    serialized = pickle.dumps(data)
    if dataset_path.exists() and dataset_path.read_bytes() != serialized:
        raise ValueError("Derived split changed; use a new output directory")
    dataset_path.write_bytes(serialized)
    fm_config = copy.deepcopy(config["fm_config"])
    graph_args = copy.deepcopy(config["graph_args"])
    if cli.smoke:
        fm_config.update(
            hidden_size=16,
            epochs=2,
            min_epochs=2,
            num_blocks=2,
            last=1,
            max_len=10,
            sample_N=2,
        )
        graph_args.update(
            dimension=16, epochs=2, graph_epochs=2, hybrid_epochs=2
        )
    graph_args.update(
        data_dir=str(reference / "derived_data"),
        output=str(output / "run"),
        users=len(data["train"]),
        max_train=crop["max_train"],
        seed=cli.seed,
        device="cpu",
        threads=cli.threads,
        budget_minutes=cli.budget_minutes,
        evaluate_test=False,
        smoke=cli.smoke,
    )
    atomic_json(
        reference / "iteration_protocol.json",
        {
            "original_test_used": False,
            "original_validation_used": False,
            "users": sorted(data["train"]),
            "model_args": graph_args,
            "verification_audit_role": (
                "training-derived exploratory audit; "
                "historical reproduction is not a new independent test"
            ),
        },
    )
    (reference / "models").mkdir(exist_ok=True)
    atomic_json(
        reference / "models/protocol.json",
        {"source_sha256": digest(dataset_path), "fm_config": fm_config},
    )
    atomic_json(reference / "models/selection.json", selection)
    summary = {
        "recipe": config["name"],
        "crop": crop,
        "data": details,
        "selection": selection,
        "smoke": cli.smoke,
        "original_test_used": False,
        "derived_sha256": hashlib.sha256(serialized).hexdigest(),
        "output": str(output),
    }
    atomic_json(output / "launch_summary.json", summary)
    print("FROZEN_RECIPE", json.dumps(summary), flush=True)
    return reference


def run_best():
    """Launch one fixed CPU experiment, or just validate its inputs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=PROJECT / "configs/best_window.json"
    )
    parser.add_argument(
        "--data_dir", type=Path, default=PROJECT / "datasets/data"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT
        / "runs"
        / (
            "best_window_"
            + datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        ),
    )
    parser.add_argument("--seed", type=int, default=1997)
    parser.add_argument("--users", type=int)
    parser.add_argument("--max_train", type=int)
    parser.add_argument("--holdout_offset", type=int)
    parser.add_argument("--selection_seed", type=int)
    parser.add_argument("--budget_minutes", type=float, default=60)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--check_only", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    cli = parser.parse_args()
    reference = prepare(cli)
    if not cli.check_only:
        execute(
            SimpleNamespace(
                reference_run=reference,
                output=cli.output.resolve() / "run",
                seed=cli.seed,
                budget_minutes=cli.budget_minutes,
                threads=cli.threads,
                state_file=None,
                require_reference_gate=False,
            )
        )


def main():
    """Use best by default, or dispatch server and legacy commands."""
    if len(sys.argv) > 1 and sys.argv[1] == "server":
        sys.argv.pop(1)
        sys.argv[0] = str(PROJECT / "src/server_experiment.py")
        runpy.run_path(sys.argv[0], run_name="__main__")
        return
    if len(sys.argv) > 1 and sys.argv[1] in ("baseline", "fusion"):
        sys.argv[0] = str(PROJECT / "src/main.py")
        runpy.run_path(sys.argv[0], run_name="__main__")
        return
    if len(sys.argv) > 1 and sys.argv[1] == "best":
        sys.argv.pop(1)
    run_best()


if __name__ == "__main__":
    main()
