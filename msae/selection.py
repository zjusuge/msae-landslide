"""Fusion configurations and target-year selection from verified forecasts."""

from numbers import Integral

import numpy as np
import pandas as pd
from scipy.stats import qmc


def _parameters():
    # Columns: half-life, maximum state share, local amplitude, gain threshold,
    # trial step and trial set (0 combined, 1 motion, 2 expert).
    rows = [(28, 0, 0, 0, 0.25, 0)]
    rows.extend((h, 1, 0, 0, 0.25, 0) for h in (14, 28, 56))
    draws = qmc.Sobol(6, scramble=True, seed=5675).random_base2(6)
    for a, b, c, d, e, f in draws[:60]:
        rows.append(
            (
                2 ** (3.8 + 2.4 * a),
                0.35 + 0.65 * b,
                0.10 + 0.90 * c,
                0.95 * d,
                0.08 + 0.52 * e,
                int(3 * f),
            )
        )
    params = np.array(rows, dtype=float)
    params.setflags(write=False)
    return params


PARAMETERS = _parameters()
DEFAULT = 35


def parameters(config):
    """Return a copy of one full-precision row of the candidate design."""
    if (
        isinstance(config, bool)
        or not isinstance(config, Integral)
        or not 0 <= config < 64
    ):
        raise ValueError("Configuration IDs must be integers from 0 through 63.")
    return PARAMETERS[config].copy()


def adjustment_bound(config):
    """Maximum correction relative to the initial blend in local scale units."""
    _, _, amplitude, _, step, kind = parameters(config)
    k = (11, 6, 5)[int(kind)]
    return 1.25 * amplitude * step * (2 * k) / (1 + 2 * k) + 3 * 0.20 * 0.72


def station_errors(errors, stations):
    """MAE and RMSE per column, averaged equally across reporting stations."""
    errors = np.asarray(errors, dtype=float)
    stations = np.asarray(stations)
    if (
        not len(stations)
        or len(errors) != len(stations)
        or pd.isna(stations).any()
        or not np.isfinite(errors).all()
    ):
        raise ValueError("Supply finite errors and one station identifier per row.")
    scores = []
    for station in np.unique(stations):
        e = errors[stations == station]
        scores.append([np.abs(e).mean(axis=0), np.sqrt((e**2).mean(axis=0))])
    return np.mean(scores, axis=0)


def _select(history, benchmark_columns):
    wins = np.zeros(64, dtype=int)
    ratios, segments = [], []
    for _, site in history.groupby("site"):
        errors = site[list(range(64))].to_numpy() - site[["observed"]].to_numpy()
        stations = site.station.to_numpy()
        scores = station_errors(errors, stations)
        best = station_errors(site[benchmark_columns], stations).min(axis=1)
        wins += (scores + 1e-8 < best[:, None]).sum(axis=0)
        ratios.extend(scores / np.maximum(scores[:, :1], 1e-6))
        # Four equal calendar spans per site. Empty spans contribute no ratio.
        offset = (site.origin - site.origin.min()).dt.days.to_numpy()
        segment = 4 * offset // (offset.max() + 1)
        for j in np.unique(segment):
            use = segment == j
            score = station_errors(errors[use], stations[use])
            segments.extend(score / np.maximum(score[:, :1], 1e-6))
    ratios = np.array(ratios)
    objective = (
        ratios.mean(axis=0)
        + 0.5 * ratios.max(axis=0)
        + 0.2 * np.quantile(segments, 0.8, axis=0)
    )
    return int(np.lexsort((np.arange(64), objective, -wins))[0])


def annual_schedule(candidates, benchmark_errors):
    """Choose one configuration across sites for each eligible target year.

    Both frames require site, station and origin. Supply all first-year rows
    for history. The benchmark frame contains 19 absolute error columns.
    The first target year at each site contributes only to later decisions.
    """
    keys = ["site", "station", "origin"]
    names = [c for c in benchmark_errors if c not in keys]
    if len(names) != 19 or set(names).intersection(candidates.columns):
        raise ValueError("Expected 19 distinct conventional benchmark error columns.")
    for data in (candidates, benchmark_errors):
        if (
            not data.columns.is_unique
            or data[keys].isna().any().any()
            or data.duplicated(keys).any()
        ):
            raise ValueError(
                "Each forecast must have a unique site, station and origin."
            )
    cols = keys + ["observed"] + list(range(64))
    frame = candidates[cols].copy()
    frame["year"] = (frame.origin + pd.Timedelta(days=1)).dt.year
    eligible = frame.year > frame.groupby("site").year.transform("min")
    years = sorted(frame.loc[eligible & frame.observed.notna(), "year"].unique())
    frame = frame.merge(benchmark_errors, on=keys, how="left", validate="one_to_one")
    schedule = {}
    for year in years:
        prior = frame.loc[frame.observed.notna() & (frame.year < year)]
        if prior.empty or (prior[names] < 0).any().any():
            raise ValueError("Selection requires verified history and absolute errors.")
        schedule[int(year)] = _select(prior, names)
    return schedule
