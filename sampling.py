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
