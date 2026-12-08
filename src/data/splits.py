"""Derive exploratory splits exclusively from original training."""

import random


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
