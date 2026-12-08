"""Stable full-catalog metrics and actual target rank changes."""

import torch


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
