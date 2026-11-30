"""用独立分数融合模型输出一段已观察历史的 Top-K（输入为预处理后的物品 ID）。"""

import argparse
import json
import sys

# import pickle  # 正式版通过统一加载器处理源文件的零基/一基编号。
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch  # noqa: E402

from full_sequence_data import load_full_dataset  # noqa: E402
from score_fusion import load_score_fusion  # noqa: E402
from server_train import ROOT, seed_all  # noqa: E402


def recommend(model, history, max_len, alpha, top_k, device):
    """对预处理物品 ID 构成的可见历史生成 Top-K 推荐。"""
    catalog_size = model.baseline.item_embeddings.num_embeddings - 1
    if not history or any(
        not isinstance(i, int) or not 1 <= i <= catalog_size for i in history
    ):
        raise ValueError(
            "History must contain valid preprocessed item "
            "IDs in [1,catalog_size]"
        )
    if not 1 <= top_k <= catalog_size:
        raise ValueError("top_k must be between 1 and catalog_size")
    recent = history[-max_len:]
    tokens = torch.tensor(
        [[0] * (max_len - len(recent)) + recent], device=device
    )
    complete_history = torch.tensor([history], device=device)
    model.eval()
    with torch.no_grad():
        scores = model(tokens, complete_history, alpha)
        values, indices = scores.topk(top_k, dim=-1)
    return [
        dict(item_id=int(i), score=float(s))
        for i, s in zip(indices[0].tolist(), values[0].tolist())
    ]


def main():
    """加载冻结的融合模型，并输出指定历史的推荐结果。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint", type=Path, required=True, help="融合实验的 best.pt"
    )
    parser.add_argument(
        "--baseline_checkpoint",
        type=Path,
        help="迁移目录后指定同一份原始基线权重",
    )
    parser.add_argument(
        "--dataset",
        choices=["ml-100k", "amazon_beauty", "steam", "yelp"],
        default="ml-100k",
    )
    parser.add_argument(
        "--data_dir", type=Path, default=ROOT / "datasets/data"
    )
    parser.add_argument(
        "--history",
        nargs="+",
        type=int,
        required=True,
        help="Model internal IDs, 1-based",
    )
    parser.add_argument("--top_k", type=int, default=20)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--seed", type=int, default=1997)
    parser.add_argument("--threads", type=int, default=8)
    cli = parser.parse_args()
    if cli.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; explicitly choose --device cpu")
    if cli.threads < 1:
        raise ValueError("threads must be positive")
    torch.set_num_threads(cli.threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    data, mapping = load_full_dataset(
        cli.data_dir / cli.dataset / "dataset.pkl"
    )
    model, args, saved = load_score_fusion(
        cli.checkpoint, cli.device, data, cli.dataset, cli.baseline_checkpoint
    )
    if (
        getattr(args, "item_id_offset_from_source", 0)
        != mapping["item_id_offset_from_source"]
    ):
        raise ValueError(
            "Checkpoint and dataset use different item-ID conventions"
        )
    seed_all(cli.seed)
    result = recommend(
        model, cli.history, args.max_len, saved["alpha"], cli.top_k, cli.device
    )
    for row in result:
        row["source_item_id"] = (
            row["item_id"] - mapping["item_id_offset_from_source"]
        )
    print(
        json.dumps(
            dict(
                alpha=saved["alpha"],
                item_id_mapping=mapping,
                recommendations=result,
                note=(
                    "Internal preprocessed item IDs; no "
                    "history-item filtering, matching evaluation."
                ),
            ),
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
