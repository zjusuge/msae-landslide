"""Daily forecasts with a fixed one-day delay for environmental measurements."""

import numpy as np
import pandas as pd

from . import annual, model
from .dates import jan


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
    positions, observations, *, start_year, first_year=None, motion_only=False
):
    """Return one row per station and eligible issue date.

    positions contains daily displacement positions in mm. observations contains
    same-day instrument records or trailing summaries, indexed by measurement
    date. This function shifts observations by one day. Use exactly one driver
    family, with level in m, swe in mm or one or more *_depth_m channels.

    first_year starts the historical forecast library. Gain histories and
    residual updates start in start_year. The default library starts two
    calendar years earlier. Use motion_only=True for a separate refit with all
    environmental measurements masked throughout the forecast history.
    """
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
    u = observations.astype(float).shift(1)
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
    pred, baseline, diag = model.fusion(a, f[mask], g[mask])
    dt = pd.to_datetime(a["d"], unit="D")
    result = pd.DataFrame(
        dict(
            station=a["st"],
            origin=dt,
            target=dt + pd.Timedelta(days=1),
            observed=a["y"],
            reference=f[mask],
            analogue=g[mask],
            baseline=baseline,
            forecast=pred["MSAE"],
            **diag,
        )
    )
    if result.duplicated(["station", "origin"]).any():
        raise RuntimeError("Duplicate forecast origins.")
    return result
