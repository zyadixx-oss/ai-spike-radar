"""Pre-spike pattern research with control windows (to avoid "patterns" that appear everywhere).

For every spike s, the window ENDS at the last observation before the jump (s-1). Reference windows end at
observations whose NEXT observation is not a spike. Window statistics are compared by AUC with p-values from a
circular-shift test (shifting the spike train against prices keeps clustering and window overlap, so p-values
stay valid), Benjamini-Hochberg FDR, and a replication check: a pattern found in the first half of the
history must show the same direction (p < 0.05) in the second half.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import chisquare

from . import metrics as M
from .data import segment_bounds

TIME_WINDOWS = {"5s": 5, "10s": 10, "30s": 30, "1m": 60, "3m": 180, "5m": 300, "10m": 600, "15m": 900, "30m": 1800}
TICK_WINDOWS = {"50t": 50, "100t": 100, "200t": 200, "500t": 500}
STATS = ["ret", "vol", "range", "up_ratio", "entropy", "absmax", "accel", "compression"]


def _window_features(lp: np.ndarray, rc: np.ndarray, pos: np.ndarray, W: int, sigma: float) -> dict[str, np.ndarray]:
    """Per-observation statistics of the window of the last W returns ending at that observation
    (vectorised; NaN where the window would cross a data gap)."""
    sr = pd.Series(rc)
    ok = pos >= W
    sig = sigma or 1.0
    up = pd.Series((rc > 0).astype(float)).rolling(W, min_periods=W).mean().to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        ent = -(up * np.log2(np.clip(up, 1e-12, 1)) + (1 - up) * np.log2(np.clip(1 - up, 1e-12, 1)))
    vol = sr.rolling(W, min_periods=W).std(ddof=0).to_numpy()
    h = max(W // 2, 1)
    last_h = sr.rolling(h, min_periods=h).sum().to_numpy()
    first = sr.rolling(W - h, min_periods=W - h).sum().shift(h).to_numpy() if W - h > 0 else np.zeros(len(rc))
    slp = pd.Series(lp)
    rng_ = (slp.rolling(W + 1, min_periods=W + 1).max() - slp.rolling(W + 1, min_periods=W + 1).min()).to_numpy()
    long_sd = sr.rolling(4 * W, min_periods=4 * W).std(ddof=0).to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        comp = np.where(pos >= 4 * W, vol / long_sd, np.nan)
    f = {"ret": sr.rolling(W, min_periods=W).sum().to_numpy() / sig, "vol": vol / sig, "range": rng_ / sig,
         "up_ratio": up, "entropy": ent, "absmax": sr.abs().rolling(W, min_periods=W).max().to_numpy() / sig,
         "accel": (last_h - first) / sig, "compression": comp}
    return {k: np.where(ok & np.isfinite(v), v, np.nan) for k, v in f.items()}


def _auc_vs(ref_sorted: np.ndarray, vals: np.ndarray) -> float:
    """AUC of `vals` against a reference sample (probability a value exceeds a reference draw; ties = 1/2)."""
    vals = vals[np.isfinite(vals)]
    if len(vals) == 0 or len(ref_sorted) == 0:
        return float("nan")
    lo = np.searchsorted(ref_sorted, vals, side="left")
    hi = np.searchsorted(ref_sorted, vals, side="right")
    return float(np.mean((lo + hi) / 2.0) / len(ref_sorted))


def _shift_test(feat: np.ndarray, pre: np.ndarray, ref_idx: np.ndarray, lo_i: int, hi_i: int, rng, n_shift: int,  # noqa: ANN001
                stop_after: int = 10, batch: int = 100):
    """Observed AUC of pre-spike values vs reference values, and a circular-shift p-value: the spike train is
    shifted against the price series (preserving its clustering and window overlap), breaking any real link.
    Sequential Monte-Carlo (Besag & Clifford 1991): stop once `stop_after` shifted AUCs are as extreme as the
    observed one (p = h / n, clearly not significant); otherwise p = (1 + h) / (1 + n_shift)."""
    ref = np.sort(feat[ref_idx][np.isfinite(feat[ref_idx])])
    obs = _auc_vs(ref, feat[pre])
    if not np.isfinite(obs):
        return obs, float("nan"), 0
    span = hi_i - lo_i
    dev = abs(obs - 0.5)
    count, done = 0, 0
    while done < n_shift:
        k = min(batch, n_shift - done)
        for d in rng.integers(max(span // 10, 1), max(span - span // 10, 2), k):
            sh = lo_i + (pre - lo_i + d) % span
            a = _auc_vs(ref, feat[sh])
            if np.isfinite(a) and abs(a - 0.5) >= dev:
                count += 1
        done += k
        if count >= stop_after:
            return obs, count / done, int(np.isfinite(feat[pre]).sum())
    return obs, (1 + count) / (1 + n_shift), int(np.isfinite(feat[pre]).sum())


def pre_spike_patterns(epochs: np.ndarray, quotes: np.ndarray, seg: np.ndarray, spike_idx: np.ndarray,
                       rc: np.ndarray, sigma: float, seed: int = 0, max_ref: int = 200_000,
                       n_shift: int = 999) -> dict:
    """Windows ending just before each spike vs. reference windows ending at observations NOT followed by
    a spike. p-values come from a circular-shift test (valid with overlapping windows and clustered spikes);
    then Benjamini-Hochberg FDR across all tests and replication in both halves of the history."""
    rng = np.random.default_rng(seed)
    n = len(epochs)
    seg_start, _ = segment_bounds(seg)
    pos = np.arange(n) - seg_start
    lp = np.log(quotes)
    is_sp = np.zeros(n, bool)
    is_sp[spike_idx] = True
    pre = spike_idx - 1
    pre = pre[(pre > 0) & (seg[np.clip(pre, 0, n - 1)] == seg[spike_idx])]
    ref = np.where(~np.concatenate([is_sp[1:], [True]]))[0]
    if len(pre) < 20 or len(ref) < 100:
        return {"status": "insufficient_spikes", "events": int(len(pre))}
    if len(ref) > max_ref:
        ref = np.sort(rng.choice(ref, max_ref, replace=False))
    dt = float(np.median(np.diff(epochs))) if n > 2 else 1.0
    windows: dict[str, int] = {}
    for name, secs in TIME_WINDOWS.items():
        w = int(round(secs / max(dt, 1e-9)))
        if w >= 3 and w not in windows.values():
            windows[name] = w
    for name, w in TICK_WINDOWS.items():
        if w not in windows.values():
            windows[name] = w
    mid = int(np.searchsorted(pre, np.median(pre)))
    half_cut = int(pre[mid]) if mid < len(pre) else n // 2
    rows = []
    for win, W in windows.items():
        if W * 4 >= n:
            continue
        feats = _window_features(lp, rc, pos, W, sigma)
        for st in STATS:
            f = feats[st]
            auc, p, n_pre = _shift_test(f, pre, ref, 0, n, rng, n_shift)
            if not np.isfinite(auc) or n_pre < 20:
                continue
            rep = {}
            for h, (lo_i, hi_i) in (("A", (0, half_cut)), ("B", (half_cut, n))):
                pre_h, ref_h = pre[(pre >= lo_i) & (pre < hi_i)], ref[(ref >= lo_i) & (ref < hi_i)]
                if len(pre_h) >= 20 and len(ref_h) >= 100:
                    ah, ph, _ = _shift_test(f, pre_h, ref_h, lo_i, hi_i, rng, 199)
                    rep[h] = {"auc": ah, "p": ph}
            replicated = bool(rep.get("A") and rep.get("B") and rep["A"]["p"] < 0.05 and rep["B"]["p"] < 0.05
                              and (rep["A"]["auc"] - 0.5) * (rep["B"]["auc"] - 0.5) > 0)
            rv = f[ref]
            rows.append({"window": win, "window_obs": W, "stat": st, "n_pre": n_pre,
                         "n_ctrl": int(np.isfinite(rv).sum()), "pre_median": float(np.nanmedian(f[pre])),
                         "ctrl_median": float(np.nanmedian(rv)), "auc": auc, "p_value": p, "halves": rep,
                         "replicated": replicated})
    q = M.bh_fdr(np.array([r["p_value"] for r in rows])) if rows else []
    for r, qq in zip(rows, q):
        r["q_value"] = float(qq)
        r["significant"] = bool(qq < 0.05)
        r["robust"] = bool(qq < 0.05 and r["replicated"])
    rows.sort(key=lambda r: (r["p_value"], -abs(r["auc"] - 0.5)))
    return {"status": "ok", "events": int(len(pre)), "controls": int(len(ref)),
            "control_rule": "observation whose next observation is not a spike", "test": f"circular shift, {n_shift} shifts",
            "tests": rows, "n_significant": int(sum(r["significant"] for r in rows)),
            "n_robust": int(sum(r["robust"] for r in rows)),
            "interpretation": ("robust = FDR q<0.05 AND same-direction p<0.05 in both halves of history. p-values from a "
                               "circular-shift test (valid for overlapping windows). AUC 0.5 = no difference.")}


def event_study(quotes: np.ndarray, seg: np.ndarray, spike_idx: np.ndarray, sigma: float, before: int = 200,
                after: int = 200, max_events: int = 2000) -> dict:
    lp = np.log(quotes)
    n = len(quotes)
    paths = []
    for s in spike_idx[-max_events:]:
        lo, hi = s - before, s + after
        if lo < 0 or hi >= n or seg[lo] != seg[s] or seg[hi] != seg[s]:
            continue
        paths.append((lp[lo:hi + 1] - lp[s - 1]) / sigma)
    if not paths:
        return {"status": "insufficient", "events": 0}
    P = np.vstack(paths)
    return {"status": "ok", "events": int(len(P)), "offsets": list(range(-before, after + 1, 5)),
            "mean": P.mean(axis=0)[::5].tolist(), "p25": np.quantile(P, 0.25, axis=0)[::5].tolist(),
            "p75": np.quantile(P, 0.75, axis=0)[::5].tolist(), "units": "log-price change vs tick before spike, in sigma"}


def interarrival(spike_idx: np.ndarray, seg: np.ndarray, epochs: np.ndarray) -> dict:
    """Is spike timing memoryless?  Intervals are counted in observations (ticks, or minutes on the M1
    track), i.e. DISCRETE.  Memoryless discrete waiting times are geometric with a constant hazard, so:
      * goodness of fit vs the geometric distribution (chi-square, 1 estimated parameter)
      * flatness of the empirical discrete hazard across interval bins (chi-square)
    Continuous tests (KS vs exponential, Weibull fit) are biased when mean intervals are only a few steps,
    so the Weibull shape is reported as a descriptive number only when the mean interval is >= 30."""
    if len(spike_idx) < 30:
        return {"status": "insufficient", "spikes": int(len(spike_idx))}
    same = seg[spike_idx[1:]] == seg[spike_idx[:-1]]
    iv = np.diff(spike_idx)[same].astype(np.int64)
    iv_s = np.diff(epochs[spike_idx])[same].astype(float)
    if len(iv) < 30:
        return {"status": "insufficient", "spikes": int(len(spike_idx))}
    n = len(iv)
    mean = float(iv.mean())
    p = 1.0 / mean  # geometric MLE on support {1, 2, ...}
    edges = np.unique(np.round(np.quantile(iv, np.linspace(0, 1, 11))).astype(np.int64))
    edges[0] = 0
    if edges[-1] < iv.max():
        edges = np.append(edges, iv.max())
    edges = np.unique(edges)
    hz, obs, exp_gof = [], [], []
    for a, b in zip(edges[:-1], edges[1:]):
        ev = int(np.sum((iv > a) & (iv <= b)))
        at_risk = float(np.sum(np.clip(np.minimum(iv, b) - a, 0, None)))  # steps at risk in (a, b]
        hz.append({"from": int(a), "to": int(b), "events": ev, "at_risk_ticks": at_risk,
                   "hazard_per_tick": ev / at_risk if at_risk else None})
        obs.append(ev)
        exp_gof.append(n * ((1 - p) ** a - (1 - p) ** b))
    obs_a, exp_a = np.array(obs, float), np.array(exp_gof, float)
    gof = None
    if len(obs_a) > 2 and (exp_a > 0).all():
        exp_a = exp_a * obs_a.sum() / exp_a.sum()
        gof = chisquare(obs_a, exp_a, ddof=1)
    risk = np.array([h["at_risk_ticks"] for h in hz])
    exp_h = risk * (obs_a.sum() / risk.sum()) if risk.sum() else risk
    flat = chisquare(obs_a, exp_h, ddof=1) if len(obs_a) > 2 and (exp_h > 0).all() else None
    weib, weib_ci = None, None
    if mean >= 30:
        from scipy.stats import weibull_min
        c, _, _ = weibull_min.fit(iv.astype(float), floc=0)
        rng = np.random.default_rng(0)
        cs = [weibull_min.fit(rng.choice(iv, n, replace=True).astype(float), floc=0)[0] for _ in range(60)]
        weib, weib_ci = float(c), M.ci(np.array(cs))
    memoryless = bool((gof is None or gof.pvalue > 0.05) and (flat is None or flat.pvalue > 0.05))
    return {"status": "ok", "intervals": int(n), "mean_ticks": mean, "median_ticks": float(np.median(iv)),
            "cv": float(iv.std() / mean), "mean_seconds": float(iv_s.mean()),
            "gof_vs_geometric": {"stat": float(gof.statistic), "p_value": float(gof.pvalue)} if gof is not None else None,
            "hazard_bins": hz, "hazard_flatness_chi2": ({"stat": float(flat.statistic), "p_value": float(flat.pvalue)}
                                                        if flat is not None else None),
            "weibull_shape": weib, "weibull_shape_ci95": weib_ci,
            "consistent_with_memoryless": memoryless,
            "interpretation": ("Geometric fit p>0.05 and a flat hazard => time since the last spike carries no "
                               "information (a 'late' spike is NOT more likely). A rising hazard => it does.")}


def spike_stats(events: list[dict], epochs: np.ndarray) -> dict:
    if not events:
        return {"count": 0}
    mags = np.array([abs(e["ret"]) for e in events])
    sig = np.array([e["magnitude_sigma"] or np.nan for e in events])
    hours = np.array([(e["epoch"] // 3600) % 24 for e in events])
    counts = np.bincount(hours, minlength=24)
    hours_ticks = np.bincount(((epochs // 3600) % 24).astype(int), minlength=24).astype(float)
    exp = hours_ticks / hours_ticks.sum() * counts.sum() if hours_ticks.sum() else None
    chi = chisquare(counts, exp) if exp is not None and (exp > 0).all() else None
    classes = {k: int(sum(e["size_class"] == k for e in events)) for k in ("small", "medium", "large")}
    return {"count": len(events), "per_1000_ticks": len(events) / max(len(epochs), 1) * 1000,
            "abs_log_return_quantiles": dict(zip(["p10", "p25", "p50", "p75", "p90", "max"],
                                                 np.quantile(mags, [0.1, 0.25, 0.5, 0.75, 0.9, 1.0]).tolist())),
            "sigma_multiple_median": float(np.nanmedian(sig)), "size_classes": classes,
            "by_hour_utc": counts.tolist(),
            "hour_uniformity_chi2": {"stat": float(chi.statistic), "p_value": float(chi.pvalue)} if chi else None}
