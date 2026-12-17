"""Run the complete forecasting pipeline on an artificial monitoring record."""

import numpy as np
import pandas as pd

from msae import forecast


def records(seed=420):
    """Generate two instruments and a seasonal reservoir cycle on a daily grid."""
    rng = np.random.default_rng(seed)
    t = pd.date_range("2018-01-01", "2021-05-31", freq="D")
    i = np.arange(len(t))
    rain = pd.Series(rng.gamma(1.3, 6, len(i)) * (rng.random(len(i)) < 0.29), index=t)
    level = pd.Series(
        148 + 5 * np.cos(2 * np.pi * i / 365.25) + rng.normal(0, 0.08, len(i)), index=t
    )
    obs = pd.DataFrame(
        dict(
            rain1=rain,
            rain3=rain.rolling(3).sum(),
            rain7=rain.rolling(7).sum(),
            rain28=rain.rolling(28).sum(),
            level=level,
            change1=level.diff(),
            change7=level.diff(7),
            change28=level.diff(28),
        )
    )
    recharge = rain.ewm(halflife=4).mean().shift(2, fill_value=0)
    drawdown = -level.diff(7).shift(2).fillna(0).clip(upper=0)
    signal = 0.14 + 0.09 * recharge + 0.35 * drawdown
    p = pd.DataFrame(
        {
            name: (mult * signal + rng.normal(0, 0.13, len(t))).cumsum()
            for name, mult in [("A", 1.0), ("B", 0.76)]
        }
    )
    return p, obs


def main():
    positions, observations = records()
    predictions = forecast(positions, observations, start_year=2021)
    rows = predictions.groupby("station", sort=False).tail(1)
    print("Synthetic example. All displacement values are in millimetres.")
    print(
        rows[
            [
                "station",
                "origin",
                "target",
                "reference",
                "analogue",
                "analogue_weight",
                "forecast",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
