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
