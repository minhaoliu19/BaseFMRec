"""Visible-window distributions and optional candidate reranking."""

import torch


def window_probabilities(histories, categories, window, prior, strength=1.0):
    """Compute smoothed category frequencies from visible trailing events."""
    if window < 1 or strength < 0:
        raise ValueError("Positive window and nonnegative smoothing required")
    probabilities = []
    for history in histories:
        ids = torch.as_tensor(history[-window:], dtype=torch.long)
        ids = ids[ids != 0]
        if len(ids):
            counts = categories[ids].sum(0)
            probabilities.append(
                (counts + strength * prior) / (len(ids) + strength)
            )
        else:
            probabilities.append(prior.clone())
    return torch.stack(probabilities)


def _validate_distributions(probabilities, prior):
    """Reject malformed category distributions before deriving a signal."""
    if (
        probabilities.ndim != 2
        or prior.ndim != 1
        or probabilities.size(1) != prior.numel()
    ):
        raise ValueError("Matching batch/category probabilities required")
    for values in (probabilities, prior):
        if not torch.isfinite(values).all() or (values < 0).any():
            raise ValueError("Finite nonnegative probabilities required")
        total = values.sum(-1)
        if not torch.allclose(total, torch.ones_like(total), atol=1e-6):
            raise ValueError("Normalized probability distributions required")


def window_confidence(probabilities, prior):
    """Measure window departure from the training prior using total variation.

    This label-free, bounded heuristic is not a calibrated probability of
    genuine interest. Equal window and prior distributions give zero.
    """
    _validate_distributions(probabilities, prior)
    return (0.5 * (probabilities - prior).abs().sum(-1)).clamp(0, 1)


def window_residual(probabilities, prior):
    """Subtract the training prior from normalized visible-window frequencies.

    The signed result sums to zero and lies in [-1, 1]. It is a ranking
    correction, not a probability. This extension uses no target labels.
    """
    _validate_distributions(probabilities, prior)
    return probabilities - prior


def window_rerank(
    scores,
    probabilities,
    categories,
    weight,
    pool=100,
    prior=None,
    preserve_margins=False,
    confidence=None,
):
    """Rerank a pool wider than K, blending rank position and probability.

    r=1..M, rank_value=1-(r-1)/(M-1).
    new_value=(1-weight)*rank_value + weight*p(category|visible_window).
    Outside-pool items keep their relative order and cannot enter the pool.
    Optional per-user confidence scales weight; zero preserves exact scores.
    A caller may supply signed prior residuals instead of raw probabilities.
    """
    if not 0 <= weight <= 1 or not 20 <= pool <= scores.size(1) - 1:
        raise ValueError("Convex weight and 20 <= pool <= catalog required")
    if weight == 0:
        return scores.clone()
    if confidence is not None:
        confidence = torch.as_tensor(
            confidence, dtype=scores.dtype, device=scores.device
        )
        if (
            confidence.shape != (len(scores),)
            or not torch.isfinite(confidence).all()
            or (confidence < 0).any()
            or (confidence > 1).any()
        ):
            raise ValueError("One finite confidence in [0, 1] per user")
    if not torch.isfinite(scores[:, 1:]).all():
        raise FloatingPointError("Nonfinite reranking input")
    original = (
        torch.argsort(scores[:, 1:], dim=1, descending=True, stable=True) + 1
    )
    candidates = original[:, :pool]
    if preserve_margins:
        base = scores.gather(1, candidates)
        minimum = base[:, -1:]
        span = (base[:, :1] - minimum).clamp_min(1e-12)
        relevance = (base - minimum) / span
    else:
        relevance = 1 - torch.arange(pool).float() / (pool - 1)
    signal = probabilities
    if prior is not None:
        # Optional bounded probability lift: neutral when window == prior.
        # This is our extension, not part of the NFGCL paper.
        signal = probabilities / (probabilities + prior.unsqueeze(0))
    probability = torch.einsum("bmk,bk->bm", categories[candidates], signal)
    effective_weight = (
        weight if confidence is None else weight * confidence[:, None]
    )
    new_values = (
        1 - effective_weight
    ) * relevance + effective_weight * probability
    positions = torch.argsort(new_values, dim=1, descending=True, stable=True)
    reordered = candidates.gather(1, positions)
    full_order = torch.cat((reordered, original[:, pool:]), dim=1)
    result = torch.full_like(scores, -torch.inf)
    result.scatter_(
        1,
        full_order,
        torch.arange(scores.size(1) - 1, 0, -1, dtype=scores.dtype).expand(
            len(scores), -1
        ),
    )
    if confidence is not None:
        result = torch.where(confidence[:, None] == 0, scores, result)
    return result


def protect_fm_head(base_scores, candidate_scores, head=5):
    """Anchor the pure FMRec head and keep the candidate tail order.

    No target labels are used. Anchors may come from outside the window
    pool, so the effective pool is its union with the FMRec head. This
    guarantees the head order only, not HR@20 or NDCG@20 improvement.
    Zero head size preserves candidate scores exactly.
    """
    if base_scores.ndim != 2 or base_scores.shape != candidate_scores.shape:
        raise ValueError("Matching two-dimensional score arrays required")
    count = base_scores.size(1) - 1
    if not 0 <= head < min(20, count + 1):
        raise ValueError("Head must be within catalog and smaller than 20")
    if (
        not torch.isfinite(base_scores[:, 1:]).all()
        or not torch.isfinite(candidate_scores[:, 1:]).all()
    ):
        raise FloatingPointError("Nonfinite head-anchor input")
    if head == 0:
        return candidate_scores.clone()
    anchors = (
        torch.argsort(base_scores[:, 1:], dim=1, descending=True, stable=True)[
            :, :head
        ]
        + 1
    )
    order = (
        torch.argsort(
            candidate_scores[:, 1:], dim=1, descending=True, stable=True
        )
        + 1
    )
    unchanged = (anchors == order[:, :head]).all(dim=1)
    if unchanged.all():
        return candidate_scores.clone()
    mask = torch.zeros_like(candidate_scores, dtype=torch.bool)
    mask.scatter_(1, anchors, True)
    tail = order[~mask.gather(1, order)].reshape(len(order), count - head)
    full_order = torch.cat((anchors, tail), dim=1)
    result = torch.full_like(candidate_scores, -torch.inf)
    result.scatter_(
        1,
        full_order,
        torch.arange(
            count, 0, -1, dtype=result.dtype, device=result.device
        ).expand(len(result), -1),
    )
    return torch.where(unchanged[:, None], candidate_scores, result)
