"""Daily forecasts with a configurable reporting delay for environmental measurements."""

from collections.abc import Mapping
from numbers import Integral

import numpy as np
import pandas as pd

from . import annual, model
from .dates import jan
from .selection import DEFAULT, parameters


def _check_frame(x, name):
    if not isinstance(x, pd.DataFrame) or x.empty:
        raise ValueError(f"{name} must be a nonempty DataFrame.")
    t = x.index
    if (
        not isinstance(t, pd.DatetimeIndex)
        or t.tz is not None
        or not t.equals(t.normalize())
    ):
        raise ValueError(f"{name} requires local calendar dates without time zones.")
    if (
        not t.is_unique
        or not t.is_monotonic_increasing
        or not t.equals(pd.date_range(t[0], t[-1]))
    ):
        raise ValueError(
            f"{name} must contain every calendar day exactly once, in order."
        )
    if not x.columns.is_unique or not all(isinstance(s, str) and s.strip() for s in x):
        raise ValueError(f"Use unique, nonempty string labels for {name}.")
    if np.isinf(x.to_numpy(float, na_value=np.nan)).any():
        raise ValueError(f"Replace infinite values in {name} by NaN.")


def forecast(
    positions,
    observations,
    *,
    start_year,
    first_year=None,
    motion_only=False,
    configuration=DEFAULT,
    observation_lag=1,
    global_only=False,
):
    """Return one row per station and eligible issue date.

    positions contains daily displacement positions in mm. observations contains
    same-day instrument records or trailing summaries, indexed by measurement
    date. The default reporting lag is one day. Use exactly one driver
    family, with level in m, swe in mm or one or more *_depth_m channels.

    first_year starts the historical forecast library. Gain histories and
    residual updates start in start_year. The default library starts two
    calendar years earlier. Use motion_only=True for a separate refit with all
    environmental measurements masked throughout the forecast history.

    configuration accepts a fixed ID, a target-year mapping or "all" for the
    candidate matrix used by annual_schedule. A mapping returns years after
    start_year and retains each selected candidate's entire prior history.
    """
    if (
        isinstance(observation_lag, bool)
        or not isinstance(observation_lag, Integral)
        or observation_lag < 1
    ):
        raise ValueError("The observation lag must be a positive integer in days.")
    _check_frame(positions, "positions")
    _check_frame(observations, "observations")
    if not positions.index.equals(observations.index):
        raise ValueError("Align both frames on the same calendar before forecasting.")
    if (
        sum(
            (
                "level" in observations,
                "swe" in observations,
                any(c.endswith("_depth_m") for c in observations),
            )
        )
        != 1
    ):
        raise ValueError("Choose one driver family: level, swe or *_depth_m.")
    first_year = start_year - 2 if first_year is None else first_year
    if (
        first_year > start_year
        or not positions.index[0].year < start_year <= positions.index[-1].year
    ):
        raise ValueError(
            "Supply earlier years for training and at least one forecast date."
        )
    p = positions.astype(float).copy()
    u = observations.astype(float).shift(observation_lag)
    if motion_only:
        u.loc[:, :] = np.nan
    raw = annual.fit(p, u, first_year, start_year)
    order = np.lexsort((raw["d"], raw["st"]))
    z = {k: v[order] for k, v in raw.items()}
    z["scale"] = np.clip(z["sd"], 0.48 * z["global_sd"], 3 * z["global_sd"])
    z["new"] = np.r_[True, z["st"][1:] != z["st"][:-1]]
    f, g = model.upstream(z, p, u)
    mask = z["d"] >= jan(start_year)
    if not mask.any():
        raise ValueError("No forecast date has 29 consecutive daily positions.")
    a = model.select(z, mask)
    f, g = f[mask], g[mask]
    inputs = model.local_inputs(a)

    def replay(config):
        return model.fusion(a, f, g, inputs, config, global_only=global_only)

    dt = pd.to_datetime(a["d"], unit="D")
    frame = pd.DataFrame(
        dict(
            station=a["st"],
            origin=dt,
            target=dt + pd.Timedelta(days=1),
            observed=a["y"],
        )
    )
    if frame.duplicated(["station", "origin"]).any():
        raise RuntimeError("Duplicate forecast origins.")
    if configuration == "all":
        if global_only or motion_only or observation_lag != 1:
            raise ValueError("Select configurations using the complete one-day inputs.")
        paths = {k: replay(k)["forecast"] for k in range(64)}
        return pd.concat([frame, pd.DataFrame(paths)], axis=1)

    frame["reference"] = f
    frame["analogue"] = g
    if isinstance(configuration, Mapping):
        year = frame.target.dt.year
        chosen = year.map(configuration)
        # The first target year builds history. A final unverified target
        # can fall outside the interval covered by a retrospective schedule.
        if ((year > start_year) & frame.observed.notna() & chosen.isna()).any():
            raise ValueError("Missing configuration for a scored target year.")
        keep = (year > start_year) & chosen.notna()
        if not keep.any():
            raise ValueError("No target year is eligible for this schedule.")
        for k in configuration.values():
            parameters(k)
        ids = chosen[keep].astype(int)
        parts = []
        for k in sorted(ids.unique()):
            ix = ids.index[ids == k]
            part = frame.loc[ix].copy()
            part["configuration"] = k
            for col, values in replay(k).items():
                part[col] = values[ix]
            parts.append(part)
        return pd.concat(parts).sort_index().reset_index(drop=True)

    for col, values in replay(configuration).items():
        frame[col] = values
    frame["configuration"] = configuration
    return frame
