"""Export visible-prefix levels, activity and weights from a frozen model."""

import argparse
import csv
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from full_sequence_data import load_full_dataset  # noqa: E402
from score_fusion import load_score_fusion  # noqa: E402


def main():
    """导出给定可见前缀中各兴趣的状态、活跃度和权重。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--baseline_checkpoint", type=Path)
    parser.add_argument("--dataset", default="ml-100k")
    parser.add_argument(
        "--data_dir", type=Path, default=ROOT / "datasets/data"
    )
    parser.add_argument(
        "--history",
        nargs="+",
        type=int,
        required=True,
        help="Observed history only, model-internal 1-based IDs",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="New CSV file; existing files are rejected",
    )
    cli = parser.parse_args()
    if cli.output.exists() or cli.output.with_suffix(".json").exists():
        raise FileExistsError("Use a fresh export path")
    torch.set_num_threads(4)
    data, mapping = load_full_dataset(
        cli.data_dir / cli.dataset / "dataset.pkl"
    )
    model, args, _ = load_score_fusion(
        cli.checkpoint, "cpu", data, cli.dataset, cli.baseline_checkpoint
    )
    if (
        getattr(args, "item_id_offset_from_source", 0)
        != mapping["item_id_offset_from_source"]
    ):
        raise ValueError(
            "Checkpoint and dataset use different item-ID conventions"
        )
    if model.head.lifecycle_version != "adaptive_v2":
        raise ValueError("Requires adaptive_v2 checkpoint")
    n = model.baseline.item_embeddings.num_embeddings
    if any(not 1 <= i < n for i in cli.history):
        raise ValueError("Invalid internal item ID")
    model.head.lifecycle.options["record_trace"] = True
    with torch.no_grad():
        model.lifecycle_scores(torch.tensor([cli.history], dtype=torch.long))
    stats = model.head.lifecycle.last_stats
    with torch.no_grad():
        levels = model.head.lifecycle.state_weights()
        power = model.head.lifecycle.learned_parameters()["activity_power"]
        joint = levels[stats["state_trace"]] * stats["activity_trace"].pow(
            power
        )
    cli.output.parent.mkdir(parents=True, exist_ok=True)
    with cli.output.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "interaction_position",
                "item_id",
                "interest_id",
                "novelty_weight",
                "state_after",
                "activity_after",
                "interest_weight_after",
            ]
        )
        for position, item in enumerate(cli.history):
            for interest in range(model.head.lifecycle.num_interests):
                writer.writerow(
                    [
                        position + 1,
                        item,
                        interest,
                        float(stats["event_weights"][0, position, interest]),
                        int(stats["state_trace"][0, position, interest]),
                        float(stats["activity_trace"][0, position, interest]),
                        float(joint[0, position, interest]),
                    ]
                )
    cli.output.with_suffix(".json").write_text(
        json.dumps(
            dict(
                history_is_observed_prefix=True,
                unit="interaction position; no timestamps",
                summary=model.head.lifecycle.summary(),
            ),
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(str(cli.output))


if __name__ == "__main__":
    main()
