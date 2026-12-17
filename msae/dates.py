"""Calendar helpers for daily monitoring records."""

import numpy as np
import pandas as pd

H = np.arange(1, 8)


def jan(year):
    return int(np.datetime64(f"{year}-01-01", "D").astype(int))


def epoch(index):
    return pd.DatetimeIndex(index).to_numpy().astype("datetime64[D]").astype(int)
