"""Standardized fusion of independently computed catalog scores."""

import torch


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
