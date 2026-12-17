"""Fit one-day annual prediction models, including the historical warm-up."""

import numpy as np, pandas as pd
from scipy.special import expit
from .dates import jan
from .features import features, norm, robust
from catboost import CatBoostRegressor
from sklearn.ensemble import ExtraTreesRegressor

SEED = 5612


def prepare(p, u, k):
    """Align the station history, lagged hydrology and next-day target."""
    ids, d, x, x0, a, _ = features(k, p, u)
    v = p.diff()
    lag = v[k].to_numpy()[ids[:, None] - np.arange(28)]
    y = (p[k].shift(-1) - p[k]).to_numpy()[ids]
    assert np.isfinite(lag).all() and np.all(np.diff(d) > 0)
    # Peer summaries are contemporaneous, computed independently of y.
    typical = v.shift(4).rolling(35, min_periods=16).median()
    vol = v.shift(4).rolling(35, min_periods=16).std().clip(0.12)
    scaled = ((v - typical) / vol).clip(-7, 7)
    peer = v.drop(columns=k)
    n = peer.count(1)
    c = []
    other = []
    for w in [1, 2, 3, 7, 14]:
        r = scaled.rolling(w).mean().drop(columns=k)
        h = peer.rolling(w).mean()
        # Finite indicators distinguish a missing station from real zero movement.
        c.extend(
            [
                r.mean(1).fillna(0),
                r.median(1).fillna(0),
                h.median(1).fillna(0),
                h.count(1),
            ]
        )
        other.append(h.median(1).fillna(v[k].rolling(w).mean()).to_numpy()[ids])
    neighbors = np.stack(other, axis=1)
    cross = np.column_stack([t.to_numpy()[ids] for t in c])
    sd = a[:, 1].clip(0.13)
    center = a[:, 0]
    now = lag[:, 0]
    speed = lag[:, :3].mean(1)
    median = np.median(lag[:, :7], axis=1)
    z = (lag - center[:, None]) / sd[:, None]
    support = expit(2.2 * (np.tanh(z[:, 0]) * np.tanh(z[:, 1]) - 0.08))
    # Use a fast estimate only for a small, repeatedly confirmed innovation.
    trend = a[:, 14]
    raw = now - trend
    anchor = (
        0.66 * trend
        + 0.34 * center
        + (
            0.31
            + 0.46
            * expit((1.6 * z[:, 0] * z[:, 1]).clip(-4, 4) - 0.8)
            * (0.35 + 0.65 * expit(5 * (a[:, 2] - 0.61) + 2.4 * a[:, 3]))
        )
        * raw.clip(-3 * sd, 3 * sd)
        + 0.15 * (trend - center)
    )
    momentum = (
        0.55 * anchor + 0.25 * speed + 0.20 * (center + raw.clip(-2 * sd, 2 * sd))
    )
    resid = np.c_[
        z[:, :12],
        np.diff(z[:, :7]),
        (trend - center) / sd,
        (speed - center) / sd,
        (anchor - center) / sd,
        (neigh := neighbors[:, 0] - neighbors[:, 2]) / sd,
        a[:, [2, 3, 7, 8]],
        a[:, 10] / sd,
        sd / (np.abs(center) + sd),
        support,
    ]
    r = (
        v[k].rolling(90, min_periods=20).sum().abs()
        / (v[k].abs().rolling(90, min_periods=20).sum() + 0.01)
    ).to_numpy()[ids]
    npeer = n.to_numpy()[ids]
    bothzero = (v.abs() < 1.0e-7).sum(1).to_numpy()[ids]
    stoppage = (bothzero == 1 + npeer) & (npeer > 0)
    diffpeer = (
        np.column_stack([lag[:, :w].mean(1) for w in [1, 2, 3, 7, 14]]) - neighbors
    )
    hyd = u.to_numpy()[ids]
    wave = np.c_[
        cross,
        diffpeer,
        diffpeer[:, 0] - diffpeer[:, 1],
        lag[:, :2].mean(1) - lag[:, 2:5].mean(1),
        stoppage,
    ]
    q = v[k].abs().shift(5).rolling(365, min_periods=20).quantile(0.975).to_numpy()[ids]
    return dict(
        d=d,
        y=y,
        x=x,
        base=x0,
        a=a,
        v=lag,
        mom=anchor,
        rel=resid.clip(-7, 7),
        rv=momentum,
        peers=neighbors,
        peerfeat=cross,
        common=wave,
        ratio=r,
        n=npeer,
        stop=stoppage,
        tail=q,
    )


def tree(x, y, q, kind="RMSE", depth=5, weights=None, seed=SEED):
    alg = CatBoostRegressor(
        loss_function=kind,
        iterations=170,
        depth=depth,
        border_count=48,
        learning_rate=0.055,
        l2_leaf_reg=4,
        random_seed=seed,
        verbose=False,
        allow_writing_files=False,
        thread_count=1,
    )
    return alg.fit(x, y, sample_weight=weights).predict(q, thread_count=1)


def forest(x, y, q, leaf=7, weights=None, seed=SEED):
    alg = ExtraTreesRegressor(
        n_estimators=140,
        min_samples_leaf=leaf,
        max_features=0.80,
        random_state=seed,
        n_jobs=1,
    )
    return alg.fit(x, y, sample_weight=weights).predict(q)


def pooled(z, tr):
    v = z["v"]
    p = z["peers"]
    arr = z["common"]
    y = z["y"]
    unit = max(0.23, np.median(abs(y[tr])) + 0.22 * np.median(abs(v[tr, :7].mean(1))))
    X = np.c_[
        z["x"],
        z["base"][:, :9] / unit,
        arr,
        p / unit,
        (z["mom"] / unit),
        np.full(len(y), unit),
    ]
    # Common velocity projected using recent median inter-station differences.
    m1 = v[:, :3].mean(1)
    m2 = v[:, :7].mean(1)
    offset = 0.6 * (m1 - p[:, 2]) + 0.4 * (m2 - p[:, 3])
    lev = 0.57 * p[:, 0] + 0.28 * p[:, 1] + 0.15 * p[:, 2] + 0.45 * offset
    lev = np.where(z["n"] > 0, lev, z["mom"])
    slope = np.c_[
        z["rel"],
        arr[:, :16],
        (p[:, 0] - p[:, 2]) / unit,
        offset / unit,
        (m1 - m2) / unit,
    ]
    return X, slope, unit, lev


def fit(p, u, first_year, start_year):
    """Fit annual learners using only targets observed before each calendar year."""
    raw = {k: prepare(p, u, k) for k in p}
    parts = []
    for yr in range(first_year, p.index[-1].year + 1):
        t = jan(yr)
        sub = []
        c = []
        meta = []
        for k, z in raw.items():
            tr = (z["d"] + 1 < t) & np.isfinite(z["y"])
            te = (z["d"] >= t) & (z["d"] < jan(yr + 1))
            if tr.sum() < 90:
                if yr >= start_year and te.any():
                    raise ValueError(
                        f"{k} has fewer than 90 verified training targets before {yr}."
                    )
                continue
            X, sl, unit, level = pooled(z, tr)
            sd = z["a"][:, 1].clip(0.13)
            c.append(
                (
                    X[tr],
                    sl[tr],
                    z["y"][tr] / unit,
                    ((z["y"][tr] - level[tr]) / sd[tr]).clip(-5, 5),
                    np.exp2((z["d"][tr] - t) / 1200.0),
                )
            )
            if not te.any():
                continue
            y = z["y"][tr]
            w = z["x"]
            a = w[tr]
            b = w[te]
            A, B = norm(a, b, cap=13)
            med = np.median(y)
            sc = max(0.16, np.median(abs(y - med)) * 1.4826)
            # Direct scalar baselines, re-fitted from all available one-day outcomes.
            cm = tree(a, y, b, "MAE", 4)
            cr = tree(a, y, b)
            et = forest(A, y, B, 7)
            rr = robust(A, y[:, None], B, reg=70)[:, 0]
            # Noise-resistant alternative: cap the response used by a split and omit slowly shifting levels.
            AX, BX = norm(z["base"][tr], z["base"][te], cap=10)
            cy = np.clip(y, med - 5 * sc, med + 5 * sc)
            clean = 0.58 * forest(AX, cy, BX, 13) + 0.42 * tree(
                z["base"][tr], cy, z["base"][te], "MAE", 3
            )
            r = z["rel"]
            a1, b1 = norm(r[tr], r[te], cap=6)
            dy = ((y - z["mom"][tr]) / sd[tr]).clip(-5, 5)
            AR = z["mom"][te] + sd[te] * robust(a1, dy[:, None], b1, reg=65)[:, 0]
            rf = z["mom"][te] + sd[te] * forest(a1, dy, b1, 16)
            cb = z["mom"][te] + sd[te] * tree(r[tr], dy, r[te], "MAE", 3)
            lag = z["v"][te]
            d = z["d"][te]
            base = z["a"][te]
            # Standardized, station-specific reference from training only.
            high = max(0.22, np.quantile(abs(z["v"][tr, :3].mean(1)), 0.99))
            assert z["d"][tr].max() + 1 < t <= d.min()

            data = dict(
                st=np.repeat(k, len(d)),
                d=d,
                yr=np.repeat(yr, len(d)),
                y=z["y"][te],
                sd=sd[te],
                high=np.full(len(d), high),
                global_sd=np.full(len(d), sc),
                global_med=np.full(len(d), med),
                Zero1=lag[:, 0] * 0,
                Last1=lag[:, 0],
                Mean3=lag[:, :3].mean(1),
                MedianWeek=np.median(lag[:, :7], axis=1),
                Robust1=rr,
                Extra1=et,
                CatL1=cm,
                CatL2=cr,
                CatDay=(cm + cr) / 2,
                DirectMean=(cm + cr + et) / 3,
                Clean1=clean,
                Inertia1=z["mom"][te],
                RelAR=AR,
                RelTree=rf,
                RelCat=cb,
                PeerLevel=level[te],
            )
            for name in ["v", "a", "ratio", "peers", "peerfeat", "stop", "tail", "n"]:
                data[name] = z[name][te]
            meta.append((X[te], sl[te], np.full(len(d), unit), data))
        if not meta:
            continue
        X, L, Y, Z, W = map(np.concatenate, zip(*c))
        Q, U, scale = map(np.concatenate, zip(*(m[:3] for m in meta)))
        A, B = norm(X, Q, cap=14)
        cb = scale * tree(X, Y, Q, weights=W)
        ma = scale * tree(X, Y, Q, "MAE", 5, weights=W)
        et = scale * forest(A, Y, B, 6, W)
        F, G = norm(L, U)
        shift1 = forest(F, Z, G, 14, W)
        shift2 = tree(L, Z, U, "MAE", 4, W)
        frame = {k: np.concatenate([i[-1][k] for i in meta]) for k in meta[0][-1]}
        frame.update(
            PoolL2=cb,
            PoolL1=ma,
            PoolExtra=et,
            PoolDay=0.40 * cb + 0.20 * ma + 0.40 * et,
            Contrast1=frame["PeerLevel"] + frame["sd"] * (0.5 * shift1 + 0.5 * shift2),
        )
        frame["UniformDay"] = np.mean(
            [
                frame[k]
                for k in ["CatDay", "Extra1", "RelCat", "PoolDay", "Inertia1", "RelAR"]
            ],
            axis=0,
        )
        parts.append(frame)

    if not parts:
        raise ValueError("No origins have enough training history.")
    f = {k: np.concatenate([a[k] for a in parts]) for k in parts[0]}
    assert all(np.isfinite(v).all() for k, v in f.items() if k not in ["y", "st"])
    return f
