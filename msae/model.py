"""Verified daily gain histories, reference and analogue construction, and residual channels."""

import numpy as np, pandas as pd
from scipy.special import expit
from .components import trajectory_terms, terms, skill, analog, one, stream, reliability

THETA = np.array(
    [
        16.6692165577274,
        0.7211690697353332,
        0.6809783531352878,
        0.15411550058051943,
        0.37530891053378584,
        1.0,
    ]
)
KEY = "MSAE"
EXPERTS = [
    "Clean1",
    "Robust1",
    "Extra1",
    "RelTree",
    "CatL1",
    "CatL2",
    "PoolL1",
    "PoolL2",
]


def upstream(z, p, u):
    """Return the conditional reference and the shrunken analogue forecast."""
    # Fixed local, shared and directional paths. Only the historical gains are updated.
    q = terms(z, trajectory_terms(z, (p, u)), p)
    v = z["v"]
    d = z["d"]
    y = z["y"]
    new = z["new"]
    sc = np.maximum(z["scale"], 0.80 * z["global_sd"])
    anchor = q["local"] + 0.24 * q["alt"]

    def assess(delta):
        return 0.5 * skill(d, new, anchor, delta, y, sc, 42.0) + 0.5 * skill(
            d, new, anchor, delta, y, sc, 210.0
        )

    peer = q["peer"]
    strength = q["strength"]
    meta = q["meta"] * (1.0 - peer * (0.92 - 0.70 * assess(q["meta"])))
    gate = strength + (q["gate"] - strength) * (
        0.20 + 0.80 * assess(q["common"] + 0.27 * q["excess"] - anchor)
    )
    pulse = q["pulse"] * (0.20 + 0.80 * np.sqrt(strength))
    recent = v[:, 1:3].mean(1)
    delta = v[:, 0] - recent
    crest = (
        expit(5.0 * (recent / z["high"] - 0.68))
        * (1 - z["stop"].astype(float))
        * strength
    )
    brake = crest * np.clip(-delta, 0.0, 3.0 * sc)
    taper = 1.0 - crest * expit(2.0 * (0.40 - delta / sc))
    floor = np.maximum(0.72 * v[:, 0], 0.32 * recent)
    pre = v[:, 1:4].mean(1)
    lead = np.clip((v[:, 1] - v[:, 3]) * 0.5, -0.24 * pre.clip(0), 0.24 * pre.clip(0))
    restart = (
        q["pausegate"]
        * q["debt"]
        * np.clip(2.0 * lead / np.maximum(0.1, pre), -0.50, 0.50)
    )
    coast = np.clip(0.58 * brake + (1.0 - taper) * 0.42 * q["accel"], 0, 4.0 * sc)
    sc = np.maximum(z["scale"], 0.72 * z["global_sd"])
    active = np.maximum(
        strength,
        expit(3.4 * (v[:, :3].mean(1) / sc - 1.60))
        * (0.2 + 0.8 * (v[:, :3] > 0).mean(1)),
    )
    episode = np.maximum(active, z["stop"].astype(float))
    dissent = np.zeros(len(d))
    for st in np.unique(z["st"]):
        if len(p.columns) == 1:
            continue
        ix = z["st"] == st
        observed = (
            p.diff()
            .drop(columns=st)
            .median(axis=1)
            .reindex(pd.to_datetime(d[ix], unit="D"))
            .values
        )
        dissent[ix] = np.isfinite(observed) * np.tanh(
            abs(np.nan_to_num(v[ix, 0] - observed)) / (1.55 * sc[ix])
        )
    gate *= 1.0 - dissent * (1.0 - episode)
    pulse *= 1.0 - dissent * (1.0 - episode)
    dyn = (
        q["short"]
        + 0.96 * q["trend"]
        + 0.58 * q["fix"]
        + q["surge"]
        + 0.055 * q["impulse"]
        + 0.30 * q["bounce"]
        - 0.25 * q["damp"]
    )
    risk = expit(q["steep"] * (q["clock0"] - 2.02))
    risk += 0.15 * q["rapid"] * (1 - risk)
    event = q["drift"] - q["gap"] * (q["partial"] + (1 - q["partial"]) * risk)

    def main(common):
        local = q["local"] + 0.54 * q["alt"] + 0.48 * meta
        shared = q["common"] + 0.20 * q["excess"]
        inc = (
            gate.clip(0.0, 1.0) * (shared - local)
            + pulse * 0.39 * q["accel"]
            + q["pausegate"] * 2.0 * (q["debt"] + restart)
            if common
            else 0.0
        )
        a = q["directional"] * dyn + peer * (local + inc) + q["single"] * local
        raw = a + q["mask"] * (event - a)
        if common:
            raw -= (1.0 - q["mask"]) * peer * np.minimum(coast, (raw - floor).clip(0))
        return raw

    f = main(True)
    sc = np.maximum(z["scale"], 0.75 * z["global_sd"])
    X = np.arcsinh(
        np.stack(
            [
                1.45 * f / sc,
                0.75 * (v[:, 0] - f) / sc,
                0.65 * (v[:, :3].mean(1) - f) / sc,
                0.45 * (v[:, :7].mean(1) - f) / sc,
                0.7 * np.log(sc),
                strength,
                0.5 * dissent,
                1.5 * q["mask"],
            ],
            axis=1,
        )
    )
    bank = np.stack(
        [
            z[k]
            for k in [
                "Clean1",
                "CatL1",
                "Extra1",
                "Robust1",
                "RelTree",
                "RelAR",
                "CatL2",
                "MedianWeek",
                "Zero1",
            ]
        ]
        + [main(False)],
        axis=1,
    )
    # Each analogue set contains earlier verified observations at one station.
    A0 = analog(d, new, y, X, f, sc, bank, 0.48, 730.0)
    confidence = (
        (1.0 - q["mask"])
        * np.clip(1.0 - 0.9 * strength, 0.1, 1.0)
        * (1.0 - 0.80 * z["stop"].astype(float))
    )
    return f, f + A0[:, 3] * confidence


def local_inputs(z, f, g):
    """Compute continuous motion memberships and the local adjustment candidates."""
    v = z["v"]
    sc = np.maximum(0.72 * z["global_sd"], z["scale"])
    delta = (v[:, :3].mean(1) - v[:, 3:10].mean(1)) / sc
    state = np.c_[
        np.clip(-delta, 0, 1), 1 - np.clip(abs(delta), 0.0, 1.0), np.clip(delta, 0, 1)
    ]
    series = np.stack(
        [
            v[:, 0],
            v[:, :3].mean(1),
            np.median(v[:, :7], 1),
            v[:, :14].mean(1),
            np.zeros(len(v)),
            z["Clean1"],
            z["RelTree"],
            z["Robust1"],
            z["Extra1"],
            z["CatL1"],
        ],
        axis=1,
    )
    mode = np.empty(len(v))
    count = np.empty(len(v))
    for i, row in enumerate(np.round(v, 6)):
        vals, c = np.unique(row, return_counts=True)
        mx = c.max()
        vals = vals[c == mx]
        mode[i] = vals[np.argmin(abs(vals - np.median(row)))]
        count[i] = mx
    series = np.c_[series, mode, np.clip((count - 3) / 7.0, 0.0, 1.0)]
    return sc, delta, state, series, np.c_[f, f, g, g]


def residual(z, sc, base):
    v = z["v"]
    f = base
    av = lambda a, b: v[:, a:b].mean(1)
    m = av(0, 7)
    older = av(7, 28)
    mid = av(0, 3)
    dev = av(1, 6)
    x = (v[:, 0] - dev) / sc
    peer = np.where(z["n"] > 0, (z["PeerLevel"] - f) / sc, 0.0)
    block = (
        np.c_[m, older, mid - dev, m - older, f, av(3, 10) - av(10, 24)] / sc[:, None]
    )
    block = np.c_[block, peer, np.tanh(m / sc) * np.minimum(abs(peer), 1.0)]
    rev = np.c_[
        x,
        (v[:, 1] - av(2, 7)) / sc,
        (v[:, 0] - v[:, 1]) / sc,
        (mid - m) / sc,
        (f - m) / sc,
        (v[:, 0] - f) / sc,
        x * np.exp(-abs(x)),
        x * np.tanh((v[:, 1] - m) * x / sc),
    ]
    dis = (np.column_stack([z[k] for k in EXPERTS]) - f[:, None]) / sc[:, None]
    X = 2.2 * np.tanh(np.stack([block, rev, 2 * dis], axis=1) / 2.2)
    assert np.isfinite(X).all()
    return stream(z["d"], z["new"], z["y"], sc, f, X)[:, 3:6]


def fusion(z, f, g, ablate=False):
    """Blend the forecasts and return the signed adjustments to the baseline."""
    # Reset the online gain and residual histories at the first scoring origin.
    sc, delta, state, series, x = local_inputs(z, f, g)
    v = z["v"]
    r, _, persist = reliability(
        pd.DataFrame({"scale": sc}),
        pd.DataFrame(v, columns=["v" + str(j) for j in range(28)]),
    )

    def path(theta):
        h = one(z["d"], z["new"], z["y"], sc, state, series, x, theta)
        base = h[:, 0].copy()
        parts = residual(z, sc, base)
        y = base + r * np.sum(0.20 * parts, axis=1)
        return y, base, parts, h

    y, base, parts, h = path(THETA)
    output = {KEY: y}
    if ablate:
        w = THETA.copy()
        w[1] = 0.0
        no, _, _, hh = path(w)
        assert (hh[:, 5] == 0).all()
        output.update(
            NoState=no,
            NoResidual=base,
            NoReliability=base + np.sum(0.20 * parts, axis=1),
        )
    diag = dict(
        state_share=h[:, 5],
        analogue_weight=h[:, 2],
        local_mm=h[:, 4],
        change_score=delta,
        persistence=persist,
        reliability_scale=r,
        persistent_mm=0.20 * r * parts[:, 0],
        reversal_mm=0.20 * r * parts[:, 1],
        disagreement_mm=0.20 * r * parts[:, 2],
    )
    return output, base, diag


def select(z, m):
    q = {k: np.ascontiguousarray(v[m]) for k, v in z.items()}
    q["new"] = np.r_[True, q["st"][1:] != q["st"][:-1]]
    return q
