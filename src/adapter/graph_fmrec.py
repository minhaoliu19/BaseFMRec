"""Frozen FMRec with trainable graph residual item embeddings."""

import copy

import torch
from torch import nn
from torch.nn import functional as F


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
