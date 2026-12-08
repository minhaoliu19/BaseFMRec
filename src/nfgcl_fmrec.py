"""NFGCL mathematics, graph-conditioned FMRec and causal window reranking.

Reference: Xiao, Ma and Sang, Information Sciences 695 (2025), 121732.
Author implementation: https://github.com/Acooool/NFGCL .
This dependency-light port retains its propagated-layer mean, first-layer
augmentation, UICC and uniformity objectives. It does not require RecBole.
"""

import copy
import math
import random
import zipfile

import torch
from torch import nn
from torch.nn import functional as F


def training_development_split(
    train, smap, users=128, max_train=80, seed=1997
):
    """Derive model/development/audit splits without original heldout data."""
    if users < 2 or max_train < 4:
        raise ValueError("Need >=2 users and >=4 retained training events")
    selected = sorted(
        random.Random(seed).sample(sorted(train), min(users, len(train)))
    )
    result = {"smap": dict(smap), "train": {}, "val": {}, "test": {}}
    for user in selected:
        sequence = [int(value) for value in train[user][-max_train:]]
        if len(sequence) < 4:
            raise ValueError("Insufficient training-only split history")
        result["train"][user] = sequence[:-2]
        result["val"][user] = sequence[-2:-1]
        result["test"][user] = sequence[-1:]
    return result


def movie_genre_categories(archive, smap):
    """Map official MovieLens metadata by source IDs, allowing many genres.

    Each event distributes one unit of evidence across its genres. Metadata
    contains no validation targets or timestamps. No archive extraction occurs.
    """
    with zipfile.ZipFile(archive) as source:
        definitions = [
            line.split("|")
            for line in source.read("ml-100k/u.genre")
            .decode("latin1")
            .splitlines()
            if line.strip()
        ]
        labels = [None] * len(definitions)
        for label, index in definitions:
            labels[int(index)] = label
        if not labels or any(label is None for label in labels):
            raise ValueError("Non-contiguous genre metadata")
        records = {}
        for line in (
            source.read("ml-100k/u.item").decode("latin1").splitlines()
        ):
            fields = line.split("|")
            if len(fields) != 5 + len(labels) or fields[0] in records:
                raise ValueError("Malformed or duplicate item metadata")
            values = [int(value) for value in fields[5:]]
            if any(value not in (0, 1) for value in values):
                raise ValueError("Genre flags must be binary")
            records[fields[0]] = values
    if set(map(int, smap.values())) != set(range(1, len(smap) + 1)):
        raise ValueError("Runtime item IDs must be one-based and contiguous")
    categories = torch.zeros(len(smap) + 1, len(labels))
    for original_id, runtime_id in smap.items():
        if str(original_id) not in records:
            raise ValueError("Source item ID absent from official metadata")
        membership = torch.tensor(records[str(original_id)], dtype=torch.float)
        if membership.sum() == 0:
            raise ValueError("Item has no genre; do not invent membership")
        categories[int(runtime_id)] = membership / membership.sum()
    return categories, labels


def normalized_graph(train, item_count):
    """Build a binary training-only bipartite graph with symmetric degrees."""
    users = sorted(train)
    edges = [
        (u, int(i))
        for u, key in enumerate(users)
        for i in sorted(set(train[key]))
    ]
    pairs = torch.tensor(edges, dtype=torch.long)
    left, right = pairs[:, 0], pairs[:, 1] + len(users)
    rows, cols = torch.cat((left, right)), torch.cat((right, left))
    size = len(users) + item_count + 1
    degrees = torch.bincount(rows, minlength=size).float().clamp_min(1)
    values = degrees[rows].rsqrt() * degrees[cols].rsqrt()
    graph = torch.sparse_coo_tensor(
        torch.stack((rows, cols)), values, (size, size)
    ).coalesce()
    return graph, pairs, users


def uniformity(values):
    """Compute original uniformity, with a defined singleton case."""
    if len(values) < 2:
        return values.sum() * 0
    normalized = F.normalize(values, dim=-1)
    logits = -2 * torch.pdist(normalized).square()
    return torch.logsumexp(logits, dim=0) - math.log(logits.numel())


def uicc(left, right, off_rate, known_positive=None):
    """Match the author's diagonal-one/off-diagonal-zero batch objective."""
    matrix = F.normalize(left, dim=-1) @ F.normalize(right, dim=-1).T
    diagonal = matrix.diagonal()
    penalized = ~torch.eye(len(left), dtype=torch.bool, device=left.device)
    if known_positive is not None:
        if known_positive.shape != matrix.shape:
            raise ValueError("Known-positive mask must match batch matrix")
        penalized = penalized & ~known_positive
    off = matrix.masked_select(penalized)
    return (
        (diagonal - 1).square().sum() + off_rate * off.square().sum()
    ) / len(left)


class NFGCL(nn.Module):
    """Training-only LightGCN graph and negative-sampling-free objective."""

    def __init__(
        self,
        graph,
        user_count,
        item_count,
        dimension=128,
        layers=2,
        eps=0.1,
        off_rate=0.01,
        gamma=0.1,
    ):
        super().__init__()
        if layers < 1 or min(user_count, item_count, dimension) < 1:
            raise ValueError("Positive graph dimensions and layers required")
        self.register_buffer("graph", graph)
        self.user_count = user_count
        self.layers = layers
        self.eps, self.off_rate, self.gamma = eps, off_rate, gamma
        self.embedding = nn.Embedding(user_count + item_count + 1, dimension)
        nn.init.xavier_uniform_(self.embedding.weight)

    def representations(self):
        """Average propagated layers, excluding ego layer as in author code."""
        current = self.embedding.weight
        propagated = []
        for _ in range(self.layers):
            current = torch.sparse.mm(self.graph, current)
            propagated.append(current)
        return torch.stack(propagated).mean(0), propagated[0]

    def forward(self, pairs):
        """Evaluate original UICC and unique-node uniformity losses."""
        final, first = self.representations()
        users = pairs[:, 0]
        items = pairs[:, 1] + self.user_count
        # Gathering first makes repeated IDs deterministic on CPU and CUDA;
        # each selected node receives exactly one first-layer residual.
        left = final[users] + self.eps * F.normalize(first[users], dim=-1)
        right = final[items] + self.eps * F.normalize(first[items], dim=-1)
        contrastive = uicc(
            left, right, self.off_rate, self.positive_mask(pairs)
        )
        spread = (
            uniformity(final[users.unique()])
            + uniformity(final[items.unique()])
        ) / 2
        return contrastive + self.gamma * spread

    def positive_mask(self, pairs):
        """Keep the original objective unchanged by default."""
        return None

    def scores(self, user_indices):
        """Score the same complete catalog used by FMRec, excluding padding."""
        final, _ = self.representations()
        result = final[user_indices] @ final[self.user_count :].T
        result[:, 0] = -torch.inf
        return result


class PositiveAwareNFGCL(NFGCL):
    """Optional extension excluding known-positive off-diagonal penalties.

    This is our adaptation, not the author's original NFGCL objective.
    The mask uses training edges only; unobserved pairs retain the old loss.
    """

    def __init__(self, graph, user_count, item_count, *args, **kwargs):
        super().__init__(graph, user_count, item_count, *args, **kwargs)
        rows, columns = graph.coalesce().indices()
        selected = (rows < user_count) & (columns >= user_count)
        self.item_stride = item_count + 1
        observed_ids = (
            (
                rows[selected] * self.item_stride
                + columns[selected]
                - user_count
            )
            .sort()
            .values
        )
        self.register_buffer("observed_ids", observed_ids, persistent=False)

    def positive_mask(self, pairs):
        """Mark every known training positive, including repeated batch IDs."""
        keys = pairs[:, 0, None] * self.item_stride + pairs[None, :, 1]
        if not self.observed_ids.numel():
            return torch.zeros_like(keys, dtype=torch.bool)
        positions = torch.searchsorted(self.observed_ids, keys)
        safe = positions.clamp_max(self.observed_ids.numel() - 1)
        return (positions < self.observed_ids.numel()) & self.observed_ids[
            safe
        ].eq(keys)


class GraphItemEmbedding(nn.Module):
    """A trainable graph residual added to frozen FMRec item embeddings."""

    def __init__(self, original, graph_items):
        super().__init__()
        self.register_buffer("original", original.detach().clone())
        self.register_buffer("graph_items", graph_items.detach().clone())
        self.projection = nn.Linear(
            graph_items.size(1), original.size(1), bias=False
        )
        nn.init.orthogonal_(self.projection.weight)
        self.raw_gate = nn.Parameter(torch.zeros(()))

    @property
    def weight(self):
        """Share the effective table across history, target and scoring."""
        residual = self.projection(self.graph_items)
        # The graph has no padding edges; keep padding's residual exactly zero.
        residual = residual * (
            torch.arange(len(residual), device=residual.device) != 0
        ).unsqueeze(-1)
        return self.original + self.raw_gate.tanh() * residual

    def forward(self, ids):
        """Look up effective embeddings while retaining adapter gradients."""
        return F.embedding(ids, self.weight)


class GraphFMRec(nn.Module):
    """Retain FMRec flow and ODE; learn only graph residual adapters."""

    def __init__(self, baseline, graph_items):
        super().__init__()
        self.core = copy.deepcopy(baseline).requires_grad_(False)
        self.core.item_embeddings = GraphItemEmbedding(
            baseline.item_embeddings.weight, graph_items
        )
        self.core.eval()

    def train(self, mode=True):
        """Keep frozen dropout deterministic and allow adapter gradients."""
        super().train(mode)
        self.core.eval()
        return self

    def forward(self, tokens, labels, train_flag=True):
        """Run the unchanged FMRec forward process with the adapted table."""
        return self.core(tokens, labels, train_flag=train_flag)

    def loss_fm_ce(self, representation, labels):
        """Use original FMRec recommendation classification loss."""
        return self.core.loss_fm_ce(representation, labels)

    def fm_rep_pre(self, representation):
        """Use the same adapted table to score every catalog item."""
        return self.core.fm_rep_pre(representation)


def calibrated_mix(first, second, weight):
    """Mix standardized real-item scores; weight zero returns exact first."""
    if not 0 <= weight <= 1 or first.shape != second.shape:
        raise ValueError("Matching score tensors and a convex weight required")
    if weight == 0:
        return first.clone()
    a, b = first[:, 1:], second[:, 1:]
    if not torch.isfinite(a).all() or not torch.isfinite(b).all():
        raise FloatingPointError("Nonfinite catalog score")
    az = (a - a.mean(-1, keepdim=True)) / a.std(
        -1, keepdim=True, unbiased=False
    ).clamp_min(1e-6)
    bz = (b - b.mean(-1, keepdim=True)) / b.std(
        -1, keepdim=True, unbiased=False
    ).clamp_min(1e-6)
    result = first.clone()
    result[:, 1:] = (1 - weight) * az + weight * bz
    result[:, 0] = -torch.inf
    return result


def cluster_categories(item_vectors, train_counts, classes=8, seed=1997):
    """Fit latent coarse clusters using training-observed items only."""
    generator = torch.Generator().manual_seed(seed)
    active = (train_counts[1:] > 0).nonzero().flatten() + 1
    if not 2 <= classes <= len(active):
        raise ValueError("Need at least as many observed items as categories")
    vectors = F.normalize(item_vectors.detach().cpu(), dim=-1)
    centers = vectors[
        active[torch.randperm(len(active), generator=generator)[:classes]]
    ].clone()
    for _ in range(30):
        assignments = (vectors[active] @ centers.T).argmax(-1)
        updated = centers.clone()
        for category in range(classes):
            members = vectors[active[assignments == category]]
            if len(members):
                updated[category] = F.normalize(members.mean(0), dim=0)
        if torch.equal(updated, centers):
            break
        centers = updated
    labels = (vectors @ centers.T).argmax(-1)
    result = F.one_hot(labels, classes).float()
    # No observed interactions imply no evidence for any coarse category.
    # Zero graph vectors must not default to category zero via argmax ties.
    result[train_counts == 0] = 1.0 / classes
    result[0] = 0
    return result, centers


def shuffle_observed_categories(categories, train_counts, seed):
    """Permute observed item rows once without changing padding or cold rows.

    This label-free control preserves the multiset of observed category
    vectors and uses a local generator so model RNG streams are unchanged.
    It destroys item-to-category association, not global category names.
    """
    if (
        categories.ndim != 2
        or train_counts.ndim != 1
        or len(categories) != len(train_counts)
        or not isinstance(seed, int)
        or isinstance(seed, bool)
        or seed < 0
    ):
        raise ValueError(
            "Matching categories/counts and nonnegative seed required"
        )
    if (
        not torch.isfinite(categories).all()
        or not torch.isfinite(train_counts).all()
        or (train_counts < 0).any()
    ):
        raise ValueError(
            "Finite categories and nonnegative train counts required"
        )
    counts = train_counts.to(categories.device)
    active = torch.nonzero(
        (counts > 0) & (torch.arange(len(counts), device=counts.device) != 0)
    ).flatten()
    generator = torch.Generator(device=categories.device).manual_seed(seed)
    permutation = torch.randperm(
        len(active), generator=generator, device=categories.device
    )
    result = categories.clone()
    result[active] = categories[active[permutation]]
    return result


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
