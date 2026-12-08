"""Spike Hunter Lab — looks for weaknesses in HOW spikes are generated, not in chart shapes.

Five tests, each with a defined null hypothesis, a valid p-value and multiple-testing control:

1. count_dispersion  — Are spikes rationed (a quota per window)? Counts in non-overlapping windows are
                       compared to the binomial variance of independent spikes. Under-dispersion => quota =>
                       a "late" spike really becomes more likely.
2. lead_lag          — Does a spike on one index announce a spike on another? Coincidences within a lag
                       vs. a circular-shift null (shifting one spike train in time keeps its clustering).
3. rate_regimes      — Does the spike rate drift over hours/days (regimes), with hour-of-day/weekday
                       effects or persistence (recent rate predicts the next period)?
4. economics         — Is hunting worth it at all? Exact expected value of always holding the spike
                       direction, catching after a wait, and fading the drift, after costs, with CIs and an
                       out-of-sample check for any parameter choice.
5. randomness        — Is there exploitable structure in the ticks between spikes? Heteroskedasticity-robust
                       autocorrelation, runs test, variance ratios.

Every function is pure (arrays in, dict out); tests/test_hunter.py runs negative and positive controls.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.stats import chi2, norm

from . import metrics as M
from .data import segment_bounds


def _bh(rows: list[dict], key: str = "p_value", alpha: float = 0.05) -> None:
    ps = np.array([r[key] for r in rows], dtype=float) if rows else np.array([])
    qs = M.bh_fdr(ps) if len(ps) else ps
    for r, q in zip(rows, qs):
        r["q_value"] = float(q)
        r["significant"] = bool(q < alpha)


# --------------------------------------------------------------------------------------------- verdicts
# Verdicts are derived ONLY from the `significant` flags, so they can be recomputed after the lab-wide FDR pass.
def v_dispersion(d: dict) -> dict:
    rows = d.get("tests", [])
    under = [r for r in rows if r["significant"] and r["dispersion"] < 1]
    over = [r for r in rows if r["significant"] and r["dispersion"] > 1]
    d["under_dispersed"], d["over_dispersed"] = bool(under), bool(over)
    d["verdict"] = ("quota-like: fewer count fluctuations than chance — spikes look rationed, a late spike IS more likely"
                    if under else "clustered: spikes come in bursts more than chance" if over else
                    "consistent with independent spikes — no quota")
    return d


def v_leadlag(d: dict) -> dict:
    sig = [r for r in d.get("tests", []) if r["significant"] and (r["lift"] or 0) > 1]
    d["significant"] = sig
    d["verdict"] = (f"{len(sig)} lead-lag link(s) survive FDR — a spike on one index raises the chance of a spike on "
                    "another" if sig else "no index announces another's spikes (all links within chance)")
    return d


def v_regimes(d: dict) -> dict:
    sig = [r["test"] for r in d.get("tests", []) if r["significant"]]
    d["verdict"] = ("rate is NOT constant: " + "; ".join(sig) if sig else
                    "spike rate is constant over time (no regimes, no time-of-day effect, no persistence)")
    return d


def v_randomness(d: dict) -> dict:
    sig = [r["test"] for r in d.get("tests", []) if r["significant"]]
    directional = [t for t in sig if "abs_returns" not in t]
    d["directional_structure"] = bool(directional)
    if directional:
        d["verdict"] = "directional structure between spikes: " + "; ".join(directional)
    elif sig:
        d["verdict"] = ("volatility clustering only: the SIZE of moves persists, their direction does not — "
                        "not directly exploitable for timing spikes")
    else:
        d["verdict"] = "ticks between spikes behave like independent noise — no exploitable structure"
    return d


def v_economics(d: dict) -> dict:
    winners = [k for k in ("catch", "fade") if (d.get(k, {}).get("out_of_sample") or {}).get("positive_with_confidence")]
    d["verdict"] = (f"positive expected value out of sample after costs: {', '.join(winners)} (needs forward confirmation)"
                    if winners else "no hunting strategy has positive expected value out of sample after costs")
    return d


# --------------------------------------------------------------------------------------------- 1. quota test
def count_dispersion(spike_idx: np.ndarray, seg: np.ndarray, windows: tuple[int, ...] = (50, 100, 200, 500, 1000, 2000, 5000),
                     min_blocks: int = 30) -> dict:
    """Spike counts in non-overlapping windows of W observations (inside gap-free segments) vs. the binomial
    variance expected if every observation independently has the same spike probability."""
    n = len(seg)
    is_sp = np.zeros(n, np.int64)
    is_sp[np.asarray(spike_idx, dtype=np.int64)] = 1
    seg_start, seg_end = segment_bounds(seg)
    pos = np.arange(n) - seg_start
    seg_len = seg_end - seg_start + 1
    rows = []
    for W in windows:
        full = (pos // W + 1) * W <= seg_len  # observation lies in a complete window
        if full.sum() < W * min_blocks:
            continue
        key = seg[full].astype(np.int64) * (n + 1) + pos[full] // W
        _, inv = np.unique(key, return_inverse=True)
        counts = np.bincount(inv, weights=is_sp[full]).astype(float)
        m = len(counts)
        p = counts.mean() / W
        if not (0 < p < 1):
            continue
        ev = W * p * (1 - p)
        var = counts.var(ddof=1)
        stat = (m - 1) * var / ev
        p_under, p_over = float(chi2.cdf(stat, m - 1)), float(chi2.sf(stat, m - 1))
        rows.append({"window": int(W), "blocks": int(m), "mean": float(counts.mean()), "variance": float(var),
                     "expected_variance": float(ev), "dispersion": float(var / ev), "p_under": p_under,
                     "p_over": p_over, "p_value": min(1.0, 2 * min(p_under, p_over))})
    _bh(rows)
    return v_dispersion({"status": "ok" if rows else "insufficient", "tests": rows})


# --------------------------------------------------------------------------------------------- 2. lead-lag
def _count_follow(a: np.ndarray, b: np.ndarray, lag: int) -> tuple[int, int]:
    """(# B spikes inside the window after each A spike, # A spikes followed by >= 1 B). lag 0 = same second."""
    if lag == 0:
        lo, hi = np.searchsorted(b, a, side="left"), np.searchsorted(b, a, side="right")
    else:
        lo, hi = np.searchsorted(b, a, side="right"), np.searchsorted(b, a + lag, side="right")
    c = hi - lo
    return int(c.sum()), int((c > 0).sum())


def lead_lag(trains: dict[str, np.ndarray], lags: tuple[int, ...] = (0, 1, 2, 3, 5, 10, 30, 60),
             n_shift: int = 999, seed: int = 0, min_spikes: int = 20, resolution: int = 1) -> dict:
    """For every ordered pair (A -> B) and lag L: are B spikes more frequent within L seconds after A spikes
    than chance? Null: circular shift of A over the common period (keeps A's own clustering).
    `resolution` = time step of the data (1 s for ticks, 60 s for minute bars): shifts are whole multiples
    of it, otherwise shifted spikes fall off the time grid and can never coincide (fake significance)."""
    rng = np.random.default_rng(seed)
    names = [k for k, v in trains.items() if len(v) >= min_spikes]
    if len(names) < 2:
        return {"status": "insufficient", "tests": []}
    t0 = max(int(trains[k].min()) for k in names)
    t1 = min(int(trains[k].max()) for k in names) + 1
    span = int(math.ceil((t1 - t0) / resolution)) * resolution
    t1 = t0 + span
    if span <= 10 * max(lags):
        return {"status": "insufficient", "tests": []}
    tr = {k: np.sort(v[(v >= t0) & (v < t1)].astype(np.int64)) for k, v in trains.items() if k in names}
    rows = []
    for A in names:
        a = tr[A]
        for B in names:
            if A == B or len(a) < min_spikes or len(tr[B]) < min_spikes:
                continue
            b = tr[B]
            rate_b = len(b) / span
            for L in lags:
                width = resolution if L == 0 else L
                obs, n_hit = _count_follow(a, b, L)
                expected = len(a) * rate_b * width
                count, done, p = 0, 0, None
                while done < n_shift:
                    steps = span // resolution
                    for d in rng.integers(max(steps // 20, 1), max(steps - steps // 20, 2), 100) * resolution:
                        sh = np.sort(t0 + (a - t0 + d) % span)
                        if _count_follow(sh, b, L)[0] >= obs:
                            count += 1
                    done += 100
                    if count >= 10:
                        p = count / done
                        break
                if p is None:
                    p = (1 + count) / (1 + done)
                base = 1 - math.exp(-rate_b * width)
                rows.append({"leader": A, "follower": B, "lag_sec": int(L), "observed": obs,
                             "expected": float(expected), "lift": float(obs / expected) if expected else None,
                             "p_follow_given_leader": n_hit / len(a), "p_follow_baseline": base,
                             "p_value": float(p)})
    _bh(rows)
    rows.sort(key=lambda r: (r["p_value"], -(r["lift"] or 0)))
    return v_leadlag({"status": "ok", "period_seconds": int(span), "pairs": len(names) * (len(names) - 1),
                      "tests": rows})


# --------------------------------------------------------------------------------------------- 3. regimes
def _perm_p(stat_fn, x: np.ndarray, rng, n: int = 999) -> float:  # noqa: ANN001
    obs = stat_fn(x)
    if not np.isfinite(obs):
        return float("nan")
    c = sum(stat_fn(rng.permutation(x)) >= obs for _ in range(n))
    return (1 + c) / (1 + n)


def rate_regimes(spike_epochs: np.ndarray, obs_epochs: np.ndarray, obs_step: float, seed: int = 0) -> dict:
    """Spike rate over time, per hour and per day: overdispersion across bins, persistence (does the last
    bin's rate predict the next?), single best changepoint, hour-of-day and weekday effects. Bins are kept
    only when >= 90% covered by observations (exposure-corrected)."""
    rng = np.random.default_rng(seed)
    out: dict = {"status": "ok", "bins": {}}
    rows = []
    for name, size in (("hour", 3600), ("day", 86400)):
        b_obs = np.bincount(((obs_epochs - obs_epochs.min()) // size).astype(np.int64))
        b_sp = np.bincount(((spike_epochs - obs_epochs.min()) // size).astype(np.int64), minlength=len(b_obs))[:len(b_obs)]
        full = b_obs >= 0.9 * size / obs_step
        c, e = b_sp[full].astype(float), b_obs[full].astype(float)
        if len(c) < 12 or c.sum() < 30:
            out["bins"][name] = {"status": "insufficient", "bins": int(len(c))}
            continue
        lam = c.sum() / e.sum()
        disp = float(np.sum((c - lam * e) ** 2 / (lam * e)))
        p_disp = float(chi2.sf(disp, len(c) - 1))
        z = (c - lam * e) / np.sqrt(lam * e)

        def ac1(v: np.ndarray) -> float:
            return float(np.corrcoef(v[:-1], v[1:])[0, 1]) if np.std(v) > 0 else float("nan")

        def max_lr(v: np.ndarray) -> float:
            cc, ee = np.cumsum(v * np.sqrt(lam * e) + lam * e), np.cumsum(e)  # back to counts
            tot_c, tot_e = cc[-1], ee[-1]
            best = 0.0
            for k in range(3, len(v) - 3):
                c1, e1, c2, e2 = cc[k], ee[k], tot_c - cc[k], tot_e - ee[k]
                ll = 0.0
                for ci, ei in ((c1, e1), (c2, e2)):
                    if ci > 0:
                        ll += ci * math.log(ci / ei)
                ll -= tot_c * math.log(tot_c / tot_e)
                best = max(best, ll)
            return best

        p_ac = _perm_p(lambda v: ac1(v), z, rng)
        lr = max_lr(z)
        p_cp = _perm_p(max_lr, z, rng, 299)
        out["bins"][name] = {"bins": int(len(c)), "rate_per_obs": float(lam), "dispersion": disp / (len(c) - 1),
                             "lag1_autocorr": ac1(z), "max_changepoint_lr": lr}
        rows += [{"test": f"{name}: rate varies more than chance", "p_value": p_disp},
                 {"test": f"{name}: rate persists (lag-1 autocorrelation)", "p_value": p_ac},
                 {"test": f"{name}: rate changepoint", "p_value": p_cp}]
    # hour-of-day and weekday effects (exposure-corrected chi-square)
    for name, fn, k in (("hour-of-day", lambda t: (t // 3600) % 24, 24), ("weekday", lambda t: (t // 86400 + 3) % 7, 7)):
        e = np.bincount(fn(obs_epochs).astype(np.int64), minlength=k).astype(float)
        c = np.bincount(fn(spike_epochs).astype(np.int64), minlength=k).astype(float)
        keep = e > 0
        if keep.sum() < 2 or c.sum() < 30:
            continue
        exp_c = e[keep] / e[keep].sum() * c.sum()
        stat = float(np.sum((c[keep] - exp_c) ** 2 / exp_c))
        rows.append({"test": f"{name} effect", "p_value": float(chi2.sf(stat, keep.sum() - 1)),
                     "rates": (c / np.where(e > 0, e, np.nan)).tolist()})
    _bh(rows)
    out["tests"] = rows
    v_regimes(out)
    out["status"] = "ok" if rows else "insufficient"
    return out


# --------------------------------------------------------------------------------------------- 4. economics
def _trade_stats(pnl: np.ndarray, per_day_factor: float, iters: int = 500, seed: int = 0) -> dict:
    pnl = pnl[np.isfinite(pnl)]
    if len(pnl) < 20:
        return {"trades": int(len(pnl)), "status": "insufficient"}
    rng = np.random.default_rng(seed)
    boots = np.array([rng.choice(pnl, len(pnl)).mean() for _ in range(iters)])
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return {"trades": int(len(pnl)), "mean_pct": float(pnl.mean()), "mean_ci95": [float(lo), float(hi)],
            "win_rate": float((pnl > 0).mean()), "per_day_pct": float(pnl.mean() * per_day_factor),
            "positive_with_confidence": bool(lo > 0),
            # one-sided bootstrap p-value for "mean > 0", so the result can enter the lab-wide FDR correction
            "p_value": float((1 + np.sum(boots <= 0)) / (iters + 1))}


def economics(epochs: np.ndarray, quotes: np.ndarray, seg: np.ndarray, spike_idx: np.ndarray, direction: int,
              cost_pct: float, seed: int = 0) -> dict:
    """Expected value (in % of price) of hunting strategies, before and after a per-trade cost.
    * hold: always in the spike direction (per day; CI from hourly blocks)
    * catch(wait, hold): enter `wait` ticks after a spike if none came, exit at the next spike or after `hold`
    * fade(hold): trade the drift right after a spike, exit at the next spike or after `hold`
    Parameters are chosen on the FIRST half of the history and evaluated on the SECOND half."""
    n = len(quotes)
    lp = np.log(quotes)
    r = np.zeros(n)
    r[1:] = np.diff(lp)
    r[1:][seg[1:] != seg[:-1]] = 0.0  # no P&L across data gaps
    dt = float(np.median(np.diff(epochs))) if n > 2 else 1.0
    per_day = 86400 / dt
    out: dict = {"status": "ok", "cost_pct_per_trade": cost_pct, "obs_per_day": per_day}
    sp = np.sort(np.asarray(spike_idx, dtype=np.int64))
    is_sp = np.zeros(n, bool)
    is_sp[sp] = True
    x = direction * r * 100  # % per observation, spike direction
    lam = is_sp.mean()
    out["decomposition"] = {"spikes_per_obs": float(lam), "mean_spike_pct": float(x[is_sp].mean()) if is_sp.any() else None,
                            "mean_drift_pct_per_obs": float(x[~is_sp].mean()),
                            "ev_pct_per_obs": float(x.mean())}
    hours = (epochs - epochs[0]) // 3600
    hourly = np.bincount(hours.astype(np.int64), weights=x)
    hourly = hourly[np.bincount(hours.astype(np.int64)) > 0]
    rng = np.random.default_rng(seed)
    boots = np.array([rng.choice(hourly, len(hourly)).sum() / len(hourly) * 24 for _ in range(500)])
    out["hold"] = {"per_day_pct": float(hourly.sum() / len(hourly) * 24), "per_day_ci95": M.ci(boots),
                   "note": "always in the spike direction, before financing/spread; positive => hunting pays on average"}
    if len(sp) < 40:
        out["status"] = "insufficient_spikes"
        return out
    mean_gap = float(np.mean(np.diff(sp)))
    seg_end = segment_bounds(seg)[1]
    nxt = np.searchsorted(sp, np.arange(n), side="right")

    def trades(entries: np.ndarray, hold: int, sign: int) -> np.ndarray:
        entries = entries[entries < n - 1]
        k = nxt[entries]
        nxt_sp = np.where(k < len(sp), sp[np.clip(k, 0, len(sp) - 1)], n - 1)
        exit_ = np.minimum(np.minimum(nxt_sp, entries + hold), seg_end[entries])
        return sign * direction * (lp[exit_] - lp[entries]) * 100 - cost_pct

    half = n // 2
    days_all, days_second = n / per_day, (n - half) / per_day
    grids = {"catch": [(w, h) for w in (0.0, 0.5, 1.0, 2.0) for h in (0.5, 1.0, 2.0)],
             "fade": [(0.0, h) for h in (0.05, 0.1, 0.25, 0.5, 1.0)]}
    results = {}
    for kind, grid in grids.items():
        table, seconds = [], []
        for w, h in grid:
            wait, hold = int(round(w * mean_gap)), max(1, int(round(h * mean_gap)))
            ent_all = sp + wait
            ok = ent_all < n - 1
            if wait:
                ec = np.clip(ent_all, 1, n - 1)
                # no spike between the last spike and the entry, and no data gap in between
                ok &= (nxt[ec - 1] == nxt[sp]) & (seg[ec] == seg[sp])
            ent = ent_all[ok]
            pnl = trades(ent, hold, 1 if kind == "catch" else -1)
            first, second = pnl[ent < half], pnl[ent >= half]
            st = _trade_stats(pnl, 0.0)
            if st.get("mean_pct") is not None:
                st["per_day_pct"] = st["mean_pct"] * len(pnl) / days_all
            table.append({"wait_obs": wait, "hold_obs": hold, "wait_x_gap": w, "hold_x_gap": h,
                          "first_half_mean_pct": float(first.mean()) if len(first) >= 20 else None, "all": st})
            seconds.append(second)
        valid = [i for i, t in enumerate(table) if t["first_half_mean_pct"] is not None]
        bi = max(valid, key=lambda i: table[i]["first_half_mean_pct"]) if valid else None
        oos = _trade_stats(seconds[bi], 0.0) if bi is not None else None
        if oos and oos.get("mean_pct") is not None:
            oos["per_day_pct"] = oos["mean_pct"] * len(seconds[bi]) / days_second
        results[kind] = {"grid": table,
                         "chosen_on_first_half": ({k: table[bi][k] for k in ("wait_x_gap", "hold_x_gap")}
                                                  if bi is not None else None),
                         "out_of_sample": oos}
    out.update(results)
    # does waiting longer help? (flat => memoryless; rising => a late spike is more likely)
    catch0 = [t for t in results["catch"]["grid"] if t["hold_x_gap"] == 1.0]
    out["wait_effect"] = [{"wait_x_gap": t["wait_x_gap"], "mean_pct": t["all"].get("mean_pct")} for t in catch0]
    return v_economics(out)


# --------------------------------------------------------------------------------------------- 5. randomness
def randomness(rc: np.ndarray, valid: np.ndarray, max_lag: int = 20) -> dict:
    """Structure in the returns BETWEEN spikes (spike returns removed). Heteroskedasticity-robust tests."""
    x = rc[valid]
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 1000 or np.std(x) == 0:
        return {"status": "insufficient"}
    xc = x - x.mean()
    s2 = np.mean(xc ** 2)
    rows = []
    for name, series in (("returns", xc), ("abs_returns", np.abs(xc) - np.abs(xc).mean())):
        v2 = np.mean(series ** 2)
        q = 0.0
        acs = []
        for k in range(1, max_lag + 1):
            num = np.mean(series[k:] * series[:-k])
            rho = num / v2
            tau = np.mean(series[k:] ** 2 * series[:-k] ** 2) / v2 ** 2
            zk = math.sqrt(n) * rho / math.sqrt(tau) if tau > 0 else 0.0
            q += zk ** 2
            acs.append(float(rho))
        rows.append({"test": f"robust autocorrelation of {name} (lags 1-{max_lag})", "stat": q,
                     "p_value": float(chi2.sf(q, max_lag)), "acf": acs[:5]})
    sgn = np.sign(xc)
    sgn = sgn[sgn != 0]
    n1, n2 = float((sgn > 0).sum()), float((sgn < 0).sum())  # floats: integer products overflow int64
    runs = 1 + int(np.sum(sgn[1:] != sgn[:-1]))
    mu = 2 * n1 * n2 / (n1 + n2) + 1
    var = 2 * n1 * n2 * (2 * n1 * n2 - n1 - n2) / ((n1 + n2) ** 2 * (n1 + n2 - 1))
    zr = (runs - mu) / math.sqrt(var) if var > 0 else 0.0
    rows.append({"test": "runs test on up/down sequence", "stat": float(zr), "p_value": float(2 * norm.sf(abs(zr)))})
    for k in (2, 5, 10, 50):
        if n < 20 * k:
            continue
        sk = np.convolve(xc, np.ones(k), "valid")
        vr = np.mean(sk ** 2) / (k * s2)
        theta = 0.0
        for j in range(1, k):
            delta = n * np.sum(xc[j:] ** 2 * xc[:-j] ** 2) / np.sum(xc ** 2) ** 2
            theta += (2 * (k - j) / k) ** 2 * delta
        z = (vr - 1) / math.sqrt(theta / n) if theta > 0 else 0.0
        rows.append({"test": f"variance ratio k={k}", "stat": float(vr), "z": float(z),
                     "p_value": float(2 * norm.sf(abs(z)))})
    _bh(rows)
    uniq = len(np.unique(np.round(x / (np.std(x) or 1), 6)))
    return v_randomness({"status": "ok", "n": int(n), "tests": rows, "distinct_step_sizes": int(uniq),
                         "kurtosis": float(np.mean(xc ** 4) / s2 ** 2)})


# --------------------------------------------------------------------------------------------- runner
def run_hunter(engine=None, persist: bool = True) -> dict:  # noqa: ANN001
    """All five tests for every discovered symbol, on ticks and on the 1-minute long history."""
    import time as _t

    from .. import db
    from ..config import settings
    from .data import load_ticks, segment_ids
    from .m1track import load_minute_series
    from .spikes import detect, log_returns
    eng = engine or db.get_engine()
    syms = [dict(r) for r in db.exec_sql("SELECT symbol, display_name, direction FROM symbols", engine=eng)]
    out: dict = {"created_at": _t.time(), "symbols": {}, "cost_pct_per_trade": settings.sim_cost_per_trade_pct}
    tick_trains, m1_trains = {}, {}
    for s in syms:
        sym, d = s["symbol"], int(s["direction"])
        res: dict = {"display_name": s["display_name"]}
        ep, q = load_ticks(sym, engine=eng)
        if len(ep) >= 5000:
            seg = segment_ids(ep)
            det = detect(ep, q, d)
            sp = np.array([e["index"] for e in det["events"]], dtype=np.int64)
            r = log_returns(q, seg)
            spk = np.nan_to_num(d * r, nan=0.0) > det["threshold"]
            rc = np.where(spk, np.nan, r)
            res["ticks"] = {"n": int(len(ep)), "days": float((ep[-1] - ep[0]) / 86400), "spikes": int(len(sp)),
                            "dispersion": count_dispersion(sp, seg),
                            "economics": economics(ep, q, seg, sp, d, settings.sim_cost_per_trade_pct),
                            "randomness": randomness(rc, np.isfinite(rc))}
            tick_trains[sym] = ep[sp]
        mep, mq, info = load_minute_series(sym, eng)
        if len(mep) >= 2000:
            mseg = segment_ids(mep)
            mdet = detect(mep, mq, d, k=settings.spike_k_m1)
            msp = np.array([e["index"] for e in mdet["events"]], dtype=np.int64)
            res["m1"] = {"n": int(len(mep)), "days": info.get("days"), "spikes": int(len(msp)),
                         "dispersion": count_dispersion(msp, mseg, windows=(5, 10, 30, 60, 120, 240, 720, 1440)),
                         "regimes": rate_regimes(mep[msp] - 60, mep - 60, 60.0),
                         "economics_hold": economics(mep, mq, mseg, msp, d, settings.sim_cost_per_trade_pct)["hold"]}
            m1_trains[sym] = mep[msp] - 60
        out["symbols"][sym] = res
    out["lead_lag_ticks"] = lead_lag(tick_trains, lags=(0, 1, 2, 3, 5, 10, 30, 60))
    out["lead_lag_m1"] = lead_lag(m1_trains, lags=(0, 60, 120, 300), n_shift=499, resolution=60)
    _lab_wide_fdr(out)
    out["seconds"] = _t.time() - out["created_at"]
    if persist:
        with eng.begin() as conn:
            conn.execute(db.research.insert().values(symbol="_HUNTER_", kind="hunter", created_at=_t.time(),
                                                     payload=db.jdump(db.clean_json(out))))
    return out


def _lab_wide_fdr(out: dict, alpha: float = 0.05) -> None:
    """One Benjamini-Hochberg correction over EVERY hypothesis tested in this lab run (all indices, all tests,
    all lead-lag pairs), then recompute every verdict. Without this, ~10 indices x 5 tests produce chance
    'findings' in almost every run."""
    pool: list[dict] = []
    for s in out["symbols"].values():
        t, m = s.get("ticks") or {}, s.get("m1") or {}
        for block in (t.get("dispersion"), t.get("randomness"), m.get("dispersion"), m.get("regimes")):
            if block:
                pool += block.get("tests", [])
        for k in ("catch", "fade"):
            oos = ((t.get("economics") or {}).get(k) or {}).get("out_of_sample")
            if oos and "p_value" in oos:
                pool.append(oos)
    for key in ("lead_lag_ticks", "lead_lag_m1"):
        pool += (out.get(key) or {}).get("tests", [])
    ps = np.array([r["p_value"] for r in pool], dtype=float)
    qs = M.bh_fdr(ps) if len(ps) else ps
    for r, q in zip(pool, qs):
        r["q_value"] = float(q)
        r["significant"] = bool(q < alpha)
        if "positive_with_confidence" in r:
            r["positive_with_confidence"] = bool(q < alpha and (r.get("mean_pct") or 0) > 0)
    for s in out["symbols"].values():
        t, m = s.get("ticks") or {}, s.get("m1") or {}
        if t.get("dispersion"):
            v_dispersion(t["dispersion"])
        if t.get("randomness") and t["randomness"].get("status") == "ok":
            v_randomness(t["randomness"])
        if t.get("economics") and t["economics"].get("status") == "ok":
            v_economics(t["economics"])
        if m.get("dispersion"):
            v_dispersion(m["dispersion"])
        if m.get("regimes") and m["regimes"].get("tests"):
            v_regimes(m["regimes"])
    for key in ("lead_lag_ticks", "lead_lag_m1"):
        if (out.get(key) or {}).get("status") == "ok":
            v_leadlag(out[key])
    out["multiple_testing"] = {"method": "Benjamini-Hochberg across the whole lab run", "hypotheses": int(len(pool)),
                               "alpha": alpha}
