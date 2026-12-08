"""Memory-bounded paired evaluation with isolated random streams."""

import csv

import torch
from torch.utils.data import DataLoader, Dataset

from server_train import restore_rng, rng_state, seed_all
from src.evaluation.ranking import target_ranks
from src.fusion.scoring import calibrated_mix
from src.interest.window import window_probabilities, window_rerank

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
