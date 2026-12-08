"""Reference implementations based on the documented spatial methodology."""

import numpy as np


def morans_i(cells, values):
    """Global Moran's I with binary queen adjacency within a facade.

    Pass unique (facade_key, row_index, floor) tuples from one building.
    Constant fields and graphs with no edges return NaN.
    """
    cells = list(cells)
    values = np.asarray(values, dtype=float)
    if len(cells) != len(values) or len(set(cells)) != len(cells):
        raise ValueError('Expected one value for each unique facade position.')
    if not np.isfinite(values).all():
        raise ValueError('Values must be finite.')
    if len(values) < 2:
        return np.nan
    lookup = {cell: i for i, cell in enumerate(cells)}
    centered = values - values.mean()
    denominator = np.dot(centered, centered)
    if denominator == 0:
        return np.nan
    numerator, weight_sum = 0.0, 0
    for i, (facade, row, floor) in enumerate(cells):
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if dx == dy == 0:
                    continue
                j = lookup.get((facade, row + dx, floor + dy))
                if j is not None:
                    numerator += centered[i] * centered[j]
                    weight_sum += 1
    return len(values) / weight_sum * numerator / denominator if weight_sum else np.nan


def facade_asymmetry(front_count, rear_count, total):
    return (front_count - rear_count) / total if total > 0 else np.nan


def vertical_center(floors, counts):
    floors, counts = np.asarray(floors, dtype=float), np.asarray(counts, dtype=float)
    return float(np.average(floors, weights=counts)) if counts.sum() > 0 else np.nan


def shannon_index(type_counts):
    counts = np.asarray(type_counts, dtype=float)
    if not np.isfinite(counts).all() or (counts < 0).any():
        raise ValueError('Type counts must be finite and nonnegative.')
    if counts.sum() == 0:
        return np.nan
    shares = counts[counts > 0] / counts.sum()
    return float(-np.sum(shares * np.log(shares)))
