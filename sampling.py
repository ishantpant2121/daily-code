"""Reproducible index and streaming sampling methods."""

import random
import math
from collections import defaultdict


def _size(value, name="size"):
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return value


def reservoir_sample(values, size, *, random_state=None):
    """Uniform sample without replacement from an iterable using O(size) memory."""
    size = _size(size)
    if not size:
        return []
    rng = random.Random(random_state)
    result = []
    for index, value in enumerate(values):
        if index < size:
            result.append(value)
        else:
            slot = rng.randrange(index + 1)
            if slot < size:
                result[slot] = value
    return result


def bootstrap_indices(population_size, sample_size=None, *, random_state=None):
    """Draw indices with replacement; defaults to the original population size."""
    population_size = _size(population_size,"population_size")
    sample_size = population_size if sample_size is None else _size(sample_size)
    if sample_size and not population_size:
        raise ValueError("cannot draw from an empty population")
    rng = random.Random(random_state)
    return [rng.randrange(population_size) for _ in range(sample_size)]


def stratified_sample_indices(labels, size, *, random_state=None):
    """Sample without replacement using deterministic largest-remainder quotas."""
    size = _size(size)
    labels = list(labels)
    if size > len(labels):
        raise ValueError("sample exceeds population")
    if not size:
        return []
    groups = defaultdict(list)
    for index,label in enumerate(labels):
        groups[label].append(index)
    alloc = {label: divmod(size*len(indices),len(labels)) for label,indices in groups.items()}
    remainder = size - sum(q for q,r in alloc.values())
    winners = set(sorted(groups,key=lambda label: -alloc[label][1])[:remainder])
    rng = random.Random(random_state)
    result = []
    for label,indices in groups.items():
        result.extend(rng.sample(indices,alloc[label][0]+int(label in winners)))
    rng.shuffle(result)
    return result


def systematic_sample_indices(population_size, size, *, random_state=None):
    """Choose a systematic sample; every index has equal inclusion probability."""
    population_size = _size(population_size,"population_size")
    size = _size(size)
    if size > population_size:
        raise ValueError("sample exceeds population")
    if not size:
        return []
    # Work in integer units of 1/size to avoid floating-point index rounding.
    offset = random.Random(random_state).randrange(population_size)
    return [(offset + index*population_size)//size for index in range(size)]


def weighted_sample_indices(weights, size, *, random_state=None):
    """Draw successively proportional to positive weights; zeros are excluded."""
    from numbers import Real
    size = _size(size)
    rng = random.Random(random_state)
    scores = []
    for index,weight in enumerate(weights):
        if isinstance(weight,bool) or not isinstance(weight,Real):
            raise ValueError("weights must be nonnegative finite numbers")
        try:
            weight = float(weight)
        except (OverflowError,ValueError):
            raise ValueError("weights must be finite") from None
        if not math.isfinite(weight) or weight < 0:
            raise ValueError("weights must be nonnegative finite numbers")
        if weight:
            # Log race times avoid overflow for tiny weights.
            u = 1.0-rng.random()
            while u == 1.0:
                u = 1.0-rng.random()
            scores.append((math.log(-math.log(u))-math.log(weight),index))
    if size > len(scores):
        raise ValueError("not enough positive weights")
    return [index for _,index in sorted(scores)[:size]]


def moving_block_bootstrap_indices(population_size, block_size, *, sample_size=None, random_state=None):
    """Resample contiguous non-circular blocks to preserve local temporal dependence."""
    population_size = _size(population_size,"population_size")
    block_size = _size(block_size,"block_size")
    sample_size = population_size if sample_size is None else _size(sample_size)
    if not 1 <= block_size <= population_size:
        raise ValueError("block_size must be between one and population_size")
    rng = random.Random(random_state)
    result = []
    while len(result) < sample_size:
        start = rng.randrange(population_size-block_size+1)
        result.extend(range(start,start+min(block_size,sample_size-len(result))))
    return result


def grouped_permutation_indices(groups, *, random_state=None):
    """Return a permutation that preserves membership in each exchangeability group."""
    buckets = defaultdict(list)
    groups = list(groups)
    for index,group in enumerate(groups):
        buckets[group].append(index)
    rng = random.Random(random_state)
    result = list(range(len(groups)))
    for indices in buckets.values():
        shuffled = indices.copy()
        rng.shuffle(shuffled)
        for original,replacement in zip(indices,shuffled):
            result[original] = replacement
    return result


def balanced_sample_indices(labels, per_class, *, replacement=False, random_state=None):
    """Draw exactly per_class indices for every observed class."""
    per_class = _size(per_class,"per_class")
    if type(replacement) is not bool:
        raise ValueError("replacement must be a boolean")
    groups = defaultdict(list)
    for index,label in enumerate(labels):
        groups[label].append(index)
    rng = random.Random(random_state)
    result = []
    for indices in groups.values():
        if not replacement and per_class > len(indices):
            raise ValueError("class has too few observations")
        result.extend(rng.choices(indices,k=per_class) if replacement else rng.sample(indices,per_class))
    rng.shuffle(result)
    return result
