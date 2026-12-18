"""Reference dates and exact attribution for fixed-history forecast replays."""

from itertools import combinations
from math import comb

import numpy as np
import pandas as pd


def reference_dates(dates, origin, *, seasonal=True):
    """Select four earlier origins at one station, using only prior years."""
    dates = pd.DatetimeIndex(dates)
    origin = pd.Timestamp(origin)
    if (dates.hasnans or not dates.is_unique or not dates.is_monotonic_increasing
            or dates.tz is not None or not dates.equals(dates.normalize())):
        raise ValueError("Supply distinct local days in chronological order.")
    dates = dates[dates.year < origin.year]
    if len(dates) < 8:
        raise ValueError("At least eight earlier origins are required.")
    if not seasonal:
        return dates[len(dates) * np.arange(1, 8, 2) // 8]
    distance = np.abs(dates.dayofyear.to_numpy() - origin.dayofyear)
    order = np.lexsort((-np.arange(len(dates)), np.minimum(distance, 366 - distance)))
    keep = []
    for i in order:
        if all(abs((dates[i] - dates[j]).days) >= 14 for j in keep):
            keep.append(i)
            if len(keep) == 4:
                return dates[keep]
    raise ValueError("Four seasonally matched dates must be at least 14 days apart.")


def attribution(values):
    """Decompose mean replay forecasts for every subset of two or four groups.

    The last axis is the subset mask, in increasing binary order. The least
    significant bit restores local motion. Leading axes are preserved. Pair
    interactions are reported in full and are already shared by the groups.
    """
    v = np.asarray(values, dtype=float)
    if v.ndim == 0 or v.shape[-1] not in (4, 16) or not np.isfinite(v).all():
        raise ValueError("Expected 4 or 16 finite subset means per origin.")
    n = v.shape[-1].bit_length() - 1
    phi = np.zeros((*v.shape[:-1], n))
    pairs = {}
    for j in range(n):
        bit = 1 << j
        for mask in range(1 << n):
            if not mask & bit:
                weight = 1 / (n * comb(n - 1, mask.bit_count()))
                phi[..., j] += weight * (v[..., mask | bit] - v[..., mask])
    for j, k in combinations(range(n), 2):
        a, b = 1 << j, 1 << k
        interaction = 0.0
        for mask in range(1 << n):
            if not mask & (a | b):
                contrast = (v[..., mask | a | b] - v[..., mask | a]
                            - v[..., mask | b] + v[..., mask])
                interaction += contrast / ((n - 1) * comb(n - 2, mask.bit_count()))
        pairs[j, k] = interaction
    magnitude = np.abs(phi).sum(axis=-1, keepdims=True)
    share = np.divide(np.abs(phi), magnitude, out=np.full_like(phi, np.nan),
                      where=magnitude > 0)
    return phi, pairs, share


def band_departures(exposure, response):
    """Signed departures from the line through the two outer band means.

    Supply five ordered band means per origin on the final axis. Compute
    these deviations before averaging within stations and then across stations.
    """
    h = np.asarray(exposure, dtype=float)
    y = np.asarray(response, dtype=float)
    if h.shape != y.shape or not h.ndim or h.shape[-1] != 5:
        raise ValueError("Supply five aligned exposure and forecast means per origin.")
    if not np.isfinite(h).all() or not np.isfinite(y).all() or (np.diff(h) <= 0).any():
        raise ValueError("Use finite means and increasing exposure bands.")
    fraction = (h[..., 1:4] - h[..., :1]) / (h[..., 4:] - h[..., :1])
    return y[..., 1:4] - y[..., :1] - fraction * (y[..., 4:] - y[..., :1])
