"""Lagged motion summaries, station context and robust regression."""

import numpy as np, pandas as pd
from scipy.special import expit
from .dates import H, epoch


def features(st, p, met):
    """Build causal predictors at origins with 29 consecutive daily positions."""
    v = p[st].diff()
    ids = np.where(p[st].rolling(29).count().eq(29))[0]
    ids = ids[ids >= 28]
    vmat = np.column_stack([v.shift(i).to_numpy()[ids] for i in range(28)])
    assert np.isfinite(vmat).all()
    days = epoch(p.index)[ids]
    X = {}
    for i in range(10):
        X["v" + str(i)] = vmat[:, i]
    for w in [2, 3, 5, 7, 14, 21, 28]:
        a = vmat[:, :w]
        X[f"avg{w}"] = a.mean(1)
        X[f"med{w}"] = np.median(a, axis=1)
        X[f"sd{w}"] = a.std(1)
        X[f"snr{w}"] = a.sum(1) / (abs(a).sum(1) + 0.01)
    speed = vmat[:, 0]
    center = np.median(vmat[:, 3:21], axis=1)
    q = np.median(abs(vmat[:, 3:21] - center[:, None]), axis=1)
    scale = np.maximum(0.09, 1.4826 * q + 0.14 * X["sd14"] + 0.04 * abs(center))
    change = (vmat[:, :7] - center[:, None]) / scale[:, None]
    X["z"] = change[:, 0]
    X["d3"] = X["avg3"] - center
    X["d7"] = X["avg7"] - X["avg21"]
    X["d14"] = X["avg14"] - X["avg28"]
    X["trend"] = np.minimum(3.0, (change[:, :4] > 1).sum(axis=1))
    X["median"] = center
    X["scale"] = scale
    X["lag1"] = (vmat[:, :13] - X["avg14"][:, None]).__mul__(
        vmat[:, 1:14] - X["avg14"][:, None]
    ).mean(1) / (X["sd14"] ** 2 + 0.02)
    theta = 2 * np.pi * p.index.dayofyear.to_numpy()[ids] / 365.25
    X["sin"] = np.sin(theta)
    X["cos"] = np.cos(theta)
    # Day-end position relative to extrapolated prior levels under a robust drift.
    cumulative = np.cumsum(vmat, axis=1)
    for w in [3, 7, 14, 28]:
        X[f"level{w}"] = np.median(
            np.arange(1, w + 1) * center[:, None] - cumulative[:, :w], axis=1
        )
    noise = abs(X["snr28"])
    rho = X["lag1"].clip(-0.6, 0.75)
    # Estimate a smooth local slope using medians at multiple scales.
    long = np.median(np.stack([X["avg14"], X["avg28"], center]), axis=0)
    short = np.median(np.stack([X["avg3"], X["med3"], X["med5"]]), axis=0)
    trend = 0.5 * X["med7"] + 0.5 * np.median(
        np.stack([X["avg7"], X["med5"], X["avg14"]]), axis=0
    )
    loc = expit(4 * rho + 2.1 * noise - 1.5)
    drift = long * (1 - loc) + loc * trend
    fast = short - drift
    damp = np.cumsum(np.exp(-np.arange(7)[None, :] / (1 + 3 * loc[:, None])), axis=1)
    level = np.clip(X["level3"], -3 * scale, 3 * scale)
    anchor = (
        H * drift[:, None]
        + damp * (loc * fast)[:, None]
        + (0.55 * (1 - loc) * level)[:, None]
    )
    steadv = H * X["avg7"][:, None]
    medv = H * X["med7"][:, None]
    # Causal estimates of a level excursion and changes confirmed by other sensors.
    zz = []
    for k in p:
        if k == st:
            continue
        b = p[k].diff()
        bm = b.shift(3).rolling(16, min_periods=10)
        zz.append(((b - bm.median()) / bm.std().clip(lower=0.1)).to_numpy()[ids])
    if zz:
        za = np.column_stack(zz)
        count = np.isfinite(za).sum(1)
        other = np.nansum(za.clip(-6, 6), axis=1) / count.clip(1)
        agree = np.nansum(np.sign(za), axis=1) / count.clip(1) * np.sign(change[:, 0])
    else:
        other = count = agree = np.zeros(len(ids))
    X["neighbors"] = count
    X["peer"] = other
    X["agree"] = agree
    X["offset"] = speed - center
    X["short_long"] = short - long
    X["level_ratio"] = abs(X["level3"]) / scale
    x0 = np.column_stack(list(X.values()))
    hydro = met.to_numpy(float)[ids]
    x = np.c_[x0, hydro]
    ok = np.isfinite(hydro).mean(1)
    aux = np.c_[
        center,
        scale,
        noise,
        rho,
        change[:, 0],
        change[:, 1],
        count,
        agree,
        other,
        ok,
        X["level3"],
        X["sd7"],
        X["sd28"],
        speed,
        trend,
        long,
        change[:, :3].mean(1),
    ]
    return (
        ids,
        days,
        x,
        x0,
        aux,
        dict(Zero=anchor * 0, Speed7=steadv, Median7=medv, Trend=anchor),
    )


def robust(X, y, Z, reg=55):
    m = np.median(y, axis=0)
    s = np.maximum(0.12, np.median(abs(y - m), axis=0) * 1.4826)
    w = np.ones(len(X))
    I = np.eye(X.shape[1]) * reg
    I[0, 0] = 1.0
    for i in range(4):
        C = X.T * w
        beta = np.linalg.solve(C @ X + I, C @ (y - m))
        w = 1 / np.maximum(1.0, np.median(abs(y - (X @ beta + m)) / s, axis=1) / 1.35)
    return Z @ beta + m


def norm(A, B, cap=5):
    med = pd.DataFrame(A).median().fillna(0).to_numpy()
    a = np.where(np.isfinite(A), A, med)
    b = np.where(np.isfinite(B), B, med)
    scale = np.maximum(np.percentile(a, 80, axis=0) - np.percentile(a, 20, axis=0), 0.1)
    return [np.c_[np.ones(len(v)), ((v - med) / scale).clip(-cap, cap)] for v in [a, b]]
