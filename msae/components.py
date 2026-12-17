"""Hydrological context, analogue retrieval and chronological forecast updates."""

"""Exact existing functions for the fixed motion features and historical analog estimates."""
import numpy as np, pandas as pd
from scipy.special import expit
from numba import njit
from .dates import epoch


def episodes(z):
    """Track departures from the recent trajectory and reset the state across gaps."""
    out = np.zeros((len(z["y"]), 9))
    for k in np.unique(z["st"]):
        prev = -100000
        active = False
        rest = 0
        for i in np.where(z["st"] == k)[0]:
            d = z["d"][i]
            v = z["v"][i]
            if d != prev + 1:
                active = False
                rest = 0
            prev = d
            if not active:
                mid = np.median(v[1:20])
                noise = max(
                    0.2,
                    1.4826 * np.median(abs(v[1:20] - mid)) + 0.13 * v[1:20].std(),
                    0.365 * z["tail"][i],
                )
                if rest:
                    rest = max(0, rest - 1) if abs(v[0] - mid) < 3 * noise else 3
                    continue
                if abs(v[0] - mid) < 3.6 * noise:
                    continue
                active = True
                drift = mid
                sd = noise
                gap = 0.0
                peak = 0.0
                size = 0.0
                age = 0
                last = 0
                quiet = 0
            step = v[0] - drift
            gap += step
            age += 1
            last += 1
            if abs(gap) > abs(peak):
                peak = gap
                if abs(step) >= size:
                    last = 0
            size = max(size, abs(step))
            ratio = gap * np.sign(peak) / (abs(peak) + 0.01)
            going = step * np.sign(peak) / (size + 0.01)
            quiet = quiet + 1 if abs(step) < sd else 0
            if (
                ratio < 0.115
                or (ratio < 0.24 and abs(gap) < max(3 * sd, 0.07 * abs(peak)))
                or age > 18
                or (age > 8 and size < 7 * sd)
            ):
                active = False
                rest = 3
                continue
            out[i] = [
                drift,
                gap,
                size / sd,
                age,
                last,
                ratio,
                going,
                abs(peak) / sd,
                sd,
            ]
    return out.T


def context(z, raw=None):
    """Derive a bounded hydrological index and concurrent evidence from other stations."""
    p, u = raw
    if "level" in u:
        h = u.level
    elif "swe" in u:
        h = u.swe
    else:
        b = u.filter(regex="_depth_m$")
        h = (
            (b - b.rolling(90, min_periods=28).median())
            / b.rolling(90, min_periods=28).std().clip(lower=0.01)
        ).median(1)
    # Relative recent decline in the locally observed driver. This feature does not assume identical mechanics.
    fast = -h.diff(3)
    mid = -h.diff(7)
    fast = fast / fast.abs().shift(1).rolling(360, min_periods=30).quantile(0.9).clip(
        0.03
    )
    mid = mid / mid.abs().shift(1).rolling(360, min_periods=30).quantile(0.9).clip(0.03)
    pressure = expit(3.2 * (0.55 * fast + 0.45 * mid - 0.16)).fillna(0.5)
    idx = np.searchsorted(epoch(p.index), z["d"])
    np.testing.assert_array_equal(epoch(p.index)[idx], z["d"])
    v = p.diff()
    level = v.shift(4).rolling(21, min_periods=14).median()
    sc = v.shift(4).rolling(21, min_periods=14).std().clip(0.17)
    vv = ((v - level) / sc).clip(-5, 5)
    unit = vv.rolling(3).mean()
    out = np.zeros((len(idx), 4))
    for k in np.unique(z["st"]):
        m = z["st"] == k
        ix = idx[m]
        a = unit.drop(columns=k)
        corroborate = a.mean(1).fillna(0)
        support = (
            a.count(1).gt(0).astype(float).rolling(90, min_periods=10).mean().fillna(0)
        )
        same = (v.abs() < 1.0e-7).sum(1).ge(2)
        out[m] = np.column_stack([pressure, corroborate, support, same])[ix]
    return out.T


def motion_terms(z, raw=None):
    v = z["v"]
    a = z["a"]
    sd = z["sd"]
    center = a[:, 0]
    now = v[:, 0]
    pressure, other, available, same = context(z, raw)
    D, gap, size, age, last, ratio, rate, peak, noise = episodes(z)
    # A shift cannot switch its own sensor to the directional regime through its amplitude.
    long = abs(z["global_med"]) / z["global_sd"]
    directional = expit(6.4 * (long - 1.07) + 2.1 * (a[:, 2] - 0.69))
    share = 1 - np.exp(-3.2 * (0.55 * (z["n"] > 0) + 0.45 * available))
    peer = (1 - directional) * share
    single = (1 - directional) * (1 - share)
    h1 = 0.46 * z["Clean1"] + 0.33 * z["CatL1"] + 0.21 * z["Extra1"]
    # Mean-reversion signal after brief noise. Use leads already observed before issuance.
    anti = (
        0.50 * v[:, 1] + 0.30 * v[:, 2] + 0.20 * v[:, 3] - np.median(v[:, 4:18], axis=1)
    ).clip(-2 * sd, 2 * sd)
    alt = 0.18 * (z["Clean1"] - z["Extra1"]) - 0.07 * anti
    common = 0.49 * z["PoolExtra"] + 0.35 * z["PoolL2"] + 0.16 * z["PoolL1"]
    excess = z["Contrast1"] - common
    growth = ((z["Mean3"] - center) / sd).clip(-6, 6)
    support = expit(1.85 * (other - 0.34)) * expit(1.8 * (growth - 0.22))
    base = 0.46 * common.clip(0) + 0.28 * z["Mean3"].clip(0) + 0.26 * sd
    accel = (
        (0.2 + 0.8 * support)
        * base
        * (0.28 + 0.72 * pressure)
        * expit(2 * (common / sd - 0.54))
    )
    prior = 0.6 * v[:, 1:4].mean(1) + 0.4 * v[:, 1:7].mean(1)
    debt = (
        z["stop"]
        * expit(3 * (prior / (abs(np.median(v[:, 7:], axis=1)) + 0.23) - 1.14))
        * prior.clip(0)
    )
    delta = now - a[:, 14]
    persistent = np.tanh((now - center) / sd) * np.tanh((v[:, 1] - center) / sd)
    stay = expit(2.4 * (persistent - 0.16))
    short = 0.74 * z["Inertia1"] + 0.14 * z["RelTree"] + 0.12 * z["RelCat"]
    # High acceleration can outgrow the historical median; do not propagate a sharp isolated sign reversal.
    trend = 0.13 * (z["CatL1"] - short) + 0.08 * (z["PoolL2"] - short)
    reverse = expit(5 * (-now / (abs(center) + 0.5) - 0.34)) * expit(
        3 * (abs(center) / sd - 0.55)
    )
    fix = reverse * (center - short)
    impulse = (0.56 + 0.44 * stay) * delta.clip(-2.5 * sd, 2.5 * sd)
    excess_speed = np.maximum(0, delta - 2.6 * sd) * expit(
        3 * ((v[:, 1] - center) / sd - 1)
    )
    cutoff = expit(5.8 * (z["Mean3"] / z["high"] - 1.0))
    surge = (0.22 * excess_speed + 0.09 * impulse) * (1 - cutoff)
    # Return clock starts with the first departure. Once observations turn back, the remaining offset can vanish quickly.
    mask = (
        expit(1.3 * (size - 8.75))
        * expit(1.35 * (peak - 7.8))
        * expit(2.3 * (abs(gap) - 1.8 * noise) / noise.clip(0.1))
        * single**1.8
    )
    time = (
        last
        + 0.28 * np.minimum(6, (age - last - 1).clip(0))
        + 0.87 * np.tanh((-rate).clip(0) * 4)
        - 0.45 * rate.clip(0, 1)
    )
    partial = expit(13 * (-rate - 0.24)) * np.minimum(1.0, (1.0 - ratio) * 2.5)
    return dict(
        local=h1,
        alt=alt,
        common=common,
        excess=excess,
        accel=accel,
        debt=debt,
        short=short,
        trend=trend,
        fix=fix,
        surge=surge,
        impulse=impulse,
        pressure=pressure,
        directional=directional,
        peer=peer,
        single=single,
        mask=mask,
        drift=D,
        gap=gap,
        time=time,
        partial=partial,
        age=age,
        size=size,
        peak=peak,
        rate=rate,
        last=last,
    )


def trajectory_terms(z, raw=None):
    q = motion_terms(z, raw)
    v = z["v"]
    sd = z["sd"]
    p = q["pressure"]
    ctr = z["a"][:, 0]
    # Ordinary observations: a robust central forecast and the short time variation of the reported level.
    quiet = (
        0.46 * z["Clean1"]
        + 0.29 * z["CatL1"]
        + 0.15 * z["Extra1"]
        + 0.10 * z["RelTree"]
    )
    diff = v[:, 0] - 0.5 * (v[:, 1] + v[:, 2])
    response = sd * np.tanh(diff / sd)
    q["local"] = quiet + 0.07 * response - 0.03 * (z["Mean3"] - ctr).clip(-sd, sd)
    q["alt"] = 0.27 * (z["Clean1"] - z["Extra1"]) + 0.09 * response
    # Multiple moving gauges reduce support for a single-instrument level excursion.
    q["mask"] *= q["single"] ** 2
    speed = (v[:, 0] - ctr) / sd
    up = q["rate"].clip(0, 1)
    # Conditional return steepens when the displacement persists at an offset and rapid movement has ceased.
    phase = q["last"] + 0.24 * (q["age"] - q["last"] - 1).clip(0, 7)
    magnitude = expit(0.16 * (q["peak"] - 19))
    jump = expit(0.22 * (q["size"] - 15))
    q["clock0"] = (
        phase
        - 0.35 * up
        + 0.65 * np.tanh(3 * (-q["rate"]).clip(0))
        + 0.32 * (jump - 0.5)
    )
    q["steep"] = 2.10 + 1.22 * magnitude
    q["outward"] = 0.5 + 0.5 * expit(8 * (up - 0.3))
    # A temporary, high-speed excursion can have a new maximum after a long interval.
    q["rapid"] = expit(1.45 * (phase - 1.25)) * jump * up
    q["common"] = (
        0.41 * z["PoolExtra"]
        + 0.35 * z["PoolL2"]
        + 0.14 * z["PoolL1"]
        + 0.10 * z["CatL1"]
    )
    q["excess"] = z["Contrast1"] - q["common"]
    q["accel"] *= 0.88 + 0.18 * expit(2 * (p - 0.60))
    # A transient fall in velocity with an active driver is less likely to persist than a sustained slowdown.
    q["bounce"] = (
        np.maximum(0, ctr - v[:, 0])
        * expit(6 * (p - 0.72))
        * expit(-2.1 * (speed + 1.1))
    )
    q["bounce"] = np.minimum(q["bounce"], 2.0 * sd)
    q["fix"] *= 1.3
    q["surge"] *= 0.70 + 1.01 * p
    saturated = expit(6 * (z["Mean3"] / z["high"] - 0.91))
    q["damp"] = saturated * (q["short"] - z["high"] * 0.87).clip(0)
    q["short"] = 0.85 * q["short"] + 0.15 * z["RelTree"]
    return q


@njit
def learn(d, new, target, pred, base, scale, days, ridge):
    # Weighted conditional projection of next residual on an expert contrast.
    # pred and base are fixed historical shadow predictors. Observe y[i] only after emitting w[i].
    out = np.zeros(len(d))
    xx = 0.0
    xy = 0.0
    ne = 0.0
    for i in range(len(d)):
        if new[i]:
            xx = 0.0
            xy = 0.0
            ne = 0.0
        else:
            f = np.exp(-(d[i] - d[i - 1]) / days)
            xx *= f
            xy *= f
            ne *= f
        out[i] = max(0.0, min(1.0, (xy - 0.18 * np.sqrt(xx)) / (ridge + xx))) * min(
            1.0, ne / 12.0
        )
        if np.isfinite(target[i]):
            x = max(-2.0, min(2.0, (pred[i] - base[i]) / scale[i]))
            y = max(-3.0, min(3.0, (target[i] - base[i]) / scale[i]))
            xx += x * x
            xy += x * y
            ne += 1.0
    return out


def terms(z, q, p):
    base = q["local"] + 0.54 * q["alt"]
    sc = np.maximum(z["scale"], 0.75 * z["global_sd"])

    def project(pred, tau, pen):
        return learn(z["d"], z["new"], z["y"], pred, base, sc, tau, pen)

    # Nonnegative, regularized forecast contrasts. No label from the origin or later is used.
    expert = np.zeros(len(base))
    w = np.zeros(len(base))
    for name in ["Clean1", "CatL1", "Extra1", "RelTree", "Robust1"]:
        h = z[name]
        gain = 0.5 * project(h, 28.0, 1.0) + 0.5 * project(h, 112.0, 2.0)
        expert += gain * np.clip(h - base, -1.6 * sc, 1.6 * sc)
        w += gain
    q["meta"] = expert / np.maximum(1.0, w)
    q["expertweight"] = np.minimum(w, 1.0)
    peer = np.zeros(len(base))
    coverage = np.zeros(len(base))
    inc = p.diff().rolling(3).mean()
    for s in np.unique(z["st"]):
        ids = z["st"] == s
        if len(p.columns) == 1:
            continue
        other = inc.drop(columns=s).reindex(pd.to_datetime(z["d"][ids], unit="D"))
        peer[ids] = other.median(axis=1).fillna(0).to_numpy()
        coverage[ids] = other.notna().mean(axis=1).to_numpy()
    shadow = q["common"] + 0.20 * q["excess"]
    trust = 0.55 * project(shadow, 35.0, 1.8) + 0.45 * project(shadow, 140.0, 4.0)
    # A coherent multi-day signal may transfer immediately even when the recent shadow is uncertain.
    norm = np.maximum(z["global_sd"], 0.45 * z["scale"])
    own = z["Mean3"]
    v = z["v"]
    coh = np.minimum(np.maximum(0, own), np.maximum(0, peer)) / norm
    persistence = (v[:, :3] > 0.15 * norm[:, None]).mean(axis=1)
    strength = (
        expit(3.4 * (coh - 1.75)) * (0.35 + 0.65 * persistence) * np.sqrt(coverage)
    )
    q["strength"] = strength
    q["trust"] = trust
    q["gate"] = strength + (1 - strength) * (0.38 * trust) * np.sqrt(coverage)
    q["pulse"] = np.sqrt(strength) * (0.5 + 0.5 * expit(3.0 * (q["pressure"] - 0.25)))
    q["pausegate"] = np.sqrt(coverage) * expit(4 * (v[:, 1:4].mean(1) / norm - 0.9))
    q["avail"] = coverage
    assert all(np.isfinite(v).all() for v in q.values())
    return q


@njit
def skill(d, new, base, step, y, sc, tau):
    n = len(y)
    xx = 0.0
    xy = 0.0
    mass = 0.0
    out = np.zeros(n)
    for i in range(n):
        if new[i]:
            xx = 0.0
            xy = 0.0
            mass = 0.0
        else:
            f = np.exp(-(d[i] - d[i - 1]) / tau)
            xx *= f
            xy *= f
            mass *= f
        out[i] = (
            min(1.0, max(0.0, (xy - 0.24 * np.sqrt(xx)) / (xx + 1.5)))
            * mass
            / (mass + 6.0)
        )
        if np.isfinite(y[i]):
            x = max(-1.6, min(1.6, step[i] / sc[i]))
            r = min(2.5, max(-2.5, (y[i] - base[i]) / sc[i]))
            xx += x * x
            xy += x * r
            mass += 1.0
    return out


@njit
def analog(d, new, y, X, f, sc, library, band, life):
    """Retrieve station-specific analogues from previously verified forecasts."""
    # Conditional empirical distribution. Calendar decay, motion distance and bounded tails.
    n = len(d)
    p = library.shape[1]
    shift = np.zeros((n, 5))
    start = 0
    for i in range(n):
        if new[i]:
            start = i
        size = i - start
        if size < 15:
            continue
        ww = np.zeros(size)
        mass = 0.0
        en = 0.0
        avg = 0.0
        benefit = np.zeros(p)
        energy = np.zeros(p)
        for j in range(start, i):
            if not np.isfinite(y[j]):
                continue
            dist = 0.0
            for h in range(X.shape[1]):
                dist += (X[j, h] - X[i, h]) ** 2
            w = np.exp(-(d[i] - d[j]) / life) / (1.0 + dist / (band * band)) ** 2
            ww[j - start] = w
            mass += w
            en += w * w
            avg += w * max(-2.8, min(2.8, (y[j] - f[i]) / sc[i]))
            r = max(-3.0, min(3.0, (y[j] - f[j]) / sc[j]))
            for h in range(p):
                step = max(-1.5, min(1.5, (library[j, h] - f[j]) / sc[j]))
                u = 0.55 * (abs(r) - abs(r - step)) + 0.45 * (2 * r * step - step**2)
                benefit[h] += w * u
                energy[h] += (w * u) ** 2
        if mass <= 1e-9:
            continue
        ess = mass**2 / en
        trust = ess / (ess + 30.0) * mass / (mass + 1.5)
        # Weighted median of observed signed increments, no temporal interpolation.
        # Locate around the forecast by monotone bisection with a bounded domain.
        lo = f[i] - 2.8 * sc[i]
        hi = f[i] + 2.8 * sc[i]
        for b in range(24):
            mid = (lo + hi) / 2.0
            sw = 0.0
            for j in range(start, i):
                if y[j] <= mid:
                    sw += ww[j - start]
            if sw >= mass * 0.5:
                hi = mid
            else:
                lo = mid
        med = ((lo + hi) * 0.5 - f[i]) / sc[i]
        center = avg / mass
        tot = 0.0
        sumw = 0.0
        pos = 0.0
        count = 0.0
        for h in range(p):
            step = max(-1.5, min(1.5, (library[i, h] - f[i]) / sc[i]))
            score = benefit[h] / np.sqrt(energy[h] + 0.0004 * mass + 0.00001)
            x = np.exp(max(-6.0, min(4.0, 1.25 * score)))
            tot += x * step
            sumw += x
            if score > 0.35:
                pos += step * (score - 0.35)
                count += score - 0.35
        shift[i, 0] = trust * sc[i] * center
        shift[i, 1] = trust * sc[i] * med
        shift[i, 2] = trust * sc[i] * tot / (1.0 + sumw)
        shift[i, 3] = trust * sc[i] * pos / (1.0 + count)
        shift[i, 4] = ess
    return shift


@njit
def one(days, new, y, sc, state, bank, x, choice):
    """Combine verified gains under absolute and squared loss before observing the next outcome."""
    half, alpha, amp, floor, look, kind = choice
    n = len(y)
    out = np.zeros((n, 6))
    # A global memory and three soft state cells, two loss types per cell.
    gain = np.zeros((4, 2, 14))
    sq = np.zeros((4, 2, 14))
    size = np.zeros(4)
    moves = np.zeros(14)
    trials = np.zeros(14)
    weights = np.zeros(14)
    nobs = 0
    for i in range(n):
        if new[i]:
            gain[:] = 0.0
            sq[:] = 0.0
            size[:] = 0.0
            nobs = 0
        else:
            dt = days[i] - days[i - 1]
            if dt <= 0:
                raise ValueError("chronology")
            fade = 2.0 ** (-dt / half)
            size *= fade
            gain *= fade
            sq *= fade * fade
        # Borrow from all states for infrequent local states. The effective mix is predictable at issue time.
        support = 0.0
        for j in range(3):
            support += state[i, j] * size[j + 1]
        local = alpha * support / (support + 8.0)
        for k in range(14):
            if k >= 3 and amp == 0.0:
                weights[k] = 0.0
                continue
            r = 5.0
            for j in range(2):
                z = gain[0, j, k] / np.sqrt(sq[0, j, k] + 1.0e-24)
                if local > 0.0:
                    level = 0.0
                    for l in range(3):
                        level += (
                            state[i, l]
                            * gain[l + 1, j, k]
                            / np.sqrt(sq[l + 1, j, k] + 1.0e-24)
                        )
                    z = (1.0 - local) * z + local * level
                r = min(r, z)
            if k < 3:
                weights[k] = max(0.0, min(1.0, r)) if nobs >= 14 else 0.0
            else:
                weights[k] = max(0.0, min(2.0, r - floor)) if nobs >= 14 else 0.0
        core = x[i, 0]
        for j in range(3):
            moves[j] = x[i, j + 1] - x[i, j]
            core += weights[j] * moves[j]
            trials[j] = x[i, j]
        total = 0.0
        sumw = 0.0
        for k in range(3, 14):
            ix = k - 3
            # The local experts are bounded relative to the current rollback point.
            step = look * max(-1.25 * sc[i], min(1.25 * sc[i], bank[i, ix] - core))
            if ix == 10:
                step *= bank[i, 11]
            moves[k] = step
            trials[k] = core
            if (kind == 1 and 5 <= ix <= 9) or (kind == 2 and (ix < 5 or ix == 10)):
                continue
            total += step * weights[k]
            sumw += weights[k]
        extra = amp * total / (1.0 + sumw)
        out[i, 0] = core + extra
        out[i, 1:4] = weights[:3]
        out[i, 4] = extra
        out[i, 5] = local
        if not np.isfinite(y[i]):
            continue
        nobs += 1
        for l in range(4):
            amount = 1.0 if l == 0 else state[i, l - 1]
            size[l] += amount
            if amount == 0.0:
                continue
            for k in range(14):
                if k >= 3 and amp == 0.0:
                    continue
                r = y[i] - trials[k]
                t = y[i] - (trials[k] + moves[k])
                if k >= 3:
                    # Limit the leverage of isolated spikes for the added local expert layer.
                    r = max(-3.0, min(3.0, r / sc[i]))
                    t = max(-3.0, min(3.0, t / sc[i]))
                for j in range(2):
                    u = amount * ((abs(r) - abs(t)) if j == 0 else (r * r - t * t))
                    gain[l, j, k] += u
                    sq[l, j, k] += u * u
    return out


@njit
def stream(day, start, y, sc, f, X):
    """Predict three residual components and update their coefficients after verification."""
    n = len(day)
    p = X.shape[2]
    out = np.zeros((n, 6))
    life = np.array([210.0, 130.0, 180.0])
    coef = np.zeros((3, p))
    cov = np.zeros((3, p, p))
    px = np.zeros(p)
    count = 0
    for i in range(n):
        if start[i]:
            count = 0
            coef[:] = 0.0
            cov[:] = 0.0
            dt = 0
            for k in range(3):
                for j in range(p):
                    cov[k, j, j] = 0.008
        else:
            dt = day[i] - day[i - 1]
            if dt <= 0:
                raise ValueError("unsorted")
        for k in range(3):
            lam = 2.0 ** (-dt / life[k])
            mu = 0.0
            h = 0.0
            for j in range(p):
                coef[k, j] *= lam
                mu += coef[k, j] * X[i, k, j]
                px[j] = 0.0
                for l in range(p):
                    cov[k, j, l] *= lam * lam
                    if j == l:
                        cov[k, j, l] += (1.0 - lam * lam) * 0.008
                    px[j] += cov[k, j, l] * X[i, k, l]
                h += px[j] * X[i, k, j]
            # Bounded influence and posterior contraction toward the anchor.
            raw = max(-0.72, min(0.72, mu)) * sc[i] if count >= 24 else 0.0
            out[i, k] = raw / (1.0 + 18.0 * h)
            out[i, 3 + k] = raw
            if np.isfinite(y[i]):
                residual = (y[i] - f[i]) / sc[i] - mu
                noise = max(1.0, abs(residual) / 2.25)
                for j in range(p):
                    coef[k, j] += px[j] * residual / (noise + h)
                    for l in range(p):
                        cov[k, j, l] -= px[j] * px[l] / (noise + h)
        if np.isfinite(y[i]):
            count += 1
    return out


def reliability(h, u):
    """Compute reliability from weekly persistence and the recent standardised departure."""
    v = u[["v" + str(i) for i in range(28)]].to_numpy()
    center = np.median(v[:, 7:], axis=1)
    scale = np.maximum(
        1.4826 * np.median(abs(v[:, 7:] - center[:, None]), axis=1), h.scale.values
    )
    z = np.max(abs(v[:, :7] - center[:, None]), axis=1) / scale
    motion = v[:, :7]
    energy = (motion**2).mean(1)
    persistent = np.divide(
        motion.mean(1) ** 2, energy, out=np.zeros(len(h)), where=energy > 0
    ).clip(0.0, 1.0)
    return (
        4.0 / (4.0 + z * z * (1.0 - persistent) ** 2),
        4.0 / (4.0 + z * z),
        persistent,
    )
