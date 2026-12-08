"""NFGCL graph construction, objectives and positive-aware extension.

Author implementation: https://github.com/Acooool/NFGCL .
The positive-aware mask is this project's optional adaptation.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F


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
