"""Training-only latent categories, metadata and frozen controls."""

import zipfile

import torch
from torch.nn import functional as F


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
