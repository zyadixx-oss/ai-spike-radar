"""Spike Hunter Lab: every test must stay silent on independent spikes (negative control) and must detect a
planted weakness of the kind it looks for (positive control). TEST data only."""
import time

import numpy as np
import pytest

from app import db
from app.research import hunter as H
from app.research.candles import build_candles
from app.research.data import segment_ids
from app.research.spikes import detect
from tests.sim import simulate


def quota_sim(n: int, block: int, seed: int, sigma: float = 1e-4):
    """Exactly one spike per block at a random position: rationed spikes (the weakness test 1 looks for)."""
    rng = np.random.default_rng(seed)
    r = rng.normal(-0.2 * sigma, sigma, n)
    pos = np.arange(0, n - block, block) + rng.integers(0, block, n // block - 1)
    r[pos] = rng.uniform(40, 160, len(pos)) * sigma
    return 1_700_000_000 + np.arange(n), 5000 * np.exp(np.cumsum(r))


def _spikes(ep, q):  # noqa: ANN001, ANN202
    return np.array([e["index"] for e in detect(ep, q, 1)["events"]], dtype=np.int64)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_dispersion_negative_control(seed):
    ep, q, _ = simulate(n=300_000, mean_gap=300, seed=seed)
    d = H.count_dispersion(_spikes(ep, q), segment_ids(ep))
    assert d["status"] == "ok" and not d["under_dispersed"] and not d["over_dispersed"], d["verdict"]


def test_dispersion_detects_quota():
    ep, q = quota_sim(300_000, 300, 1)
    d = H.count_dispersion(_spikes(ep, q), segment_ids(ep))
    assert d["under_dispersed"] and d["verdict"].startswith("quota-like")


def test_economics_matches_truth_and_detects_quota_edge():
    ep, q, _ = simulate(n=300_000, mean_gap=300, seed=4)
    seg = segment_ids(ep)
    sp = _spikes(ep, q)
    e = H.economics(ep, q, seg, sp, 1, 0.02)
    truth = float(np.sum(np.diff(np.log(q))) * 100 / ((ep[-1] - ep[0]) / 86400))  # exact realised % per day
    lo, hi = e["hold"]["per_day_ci95"]
    assert lo <= truth <= hi
    # memoryless: waiting before entering does not raise the per-trade value much (no systematic rise)
    w = [x["mean_pct"] for x in e["wait_effect"] if x["mean_pct"] is not None]
    assert max(w) - min(w) < 0.5 * abs(np.mean(w)) + 0.2
    # quota: waiting makes catching much better (late spikes are more likely) -> detected
    ep2, q2 = quota_sim(300_000, 300, 5)
    e2 = H.economics(ep2, q2, segment_ids(ep2), _spikes(ep2, q2), 1, 0.02)
    w2 = [x["mean_pct"] for x in e2["wait_effect"] if x["mean_pct"] is not None]
    assert w2[-1] > w2[0] + 0.3


def test_lead_lag_controls():
    rng = np.random.default_rng(5)
    T = 400_000
    A, B, C = (np.sort(rng.choice(T, 1300, replace=False)) for _ in range(3))
    assert not H.lead_lag({"A": A, "B": B, "C": C})["significant"]
    echo = np.sort(np.concatenate([B, A[rng.random(len(A)) < 0.4] + 3]))
    sig = H.lead_lag({"A": A, "B": echo, "C": C})["significant"]
    assert sig and all(s["leader"] == "A" and s["follower"] == "B" for s in sig)
    assert any(s["lag_sec"] == 3 for s in sig)


def test_regime_controls():
    rng = np.random.default_rng(6)
    m = 30 * 1440
    obs = 1_699_920_000 + np.arange(m) * 60
    flat = obs[rng.random(m) < 0.2]
    assert H.rate_regimes(flat, obs, 60)["verdict"].startswith("spike rate is constant")
    rate = np.where((np.arange(m) // 1440 // 3) % 2 == 1, 0.3, 0.1)
    assert H.rate_regimes(obs[rng.random(m) < rate], obs, 60)["verdict"].startswith("rate is NOT constant")


def test_randomness_controls():
    for seed in range(4):
        x = np.random.default_rng(seed).normal(0, 1, 300_000)
        assert not H.randomness(x, np.ones(len(x), bool))["directional_structure"]
    x = np.random.default_rng(9).normal(0, 1, 300_000)
    for i in range(1, len(x)):
        x[i] += 0.05 * x[i - 1]
    assert H.randomness(x, np.ones(len(x), bool))["directional_structure"]


def test_run_hunter_end_to_end(engine):
    from fastapi.testclient import TestClient
    from app.main import app
    now = int(time.time())
    for k, (sym, d) in enumerate((("TB", 1), ("TC", -1))):
        db.upsert(engine, db.symbols, {"symbol": sym, "display_name": f"Test {sym}", "family": "boom" if d > 0 else "crash",
                                       "n": 500, "direction": d, "available": True}, ["symbol"])
        ep, q, _ = simulate(n=5 * 86400, mean_gap=300, direction=d, seed=10 + k, start_epoch=now - 5 * 86400)
        c = build_candles(ep, q, 60)
        db.insert_ignore(engine, db.candles_native, [{"symbol": sym, "granularity": 60, "epoch": int(r.time), "open": r.open,
                                                      "high": r.high, "low": r.low, "close": r.close} for r in c.itertuples()])
        db.insert_ignore(engine, db.ticks, [{"symbol": sym, "epoch": int(e), "quote": float(v)}
                                            for e, v in zip(ep[-40000:], q[-40000:])])
    out = H.run_hunter(engine)
    for sym in ("TB", "TC"):
        s = out["symbols"][sym]
        assert s["ticks"]["dispersion"]["status"] == "ok" and s["m1"]["regimes"]["status"] == "ok"
        assert "verdict" in s["ticks"]["economics"] and "verdict" in s["ticks"]["randomness"]
    assert out["lead_lag_ticks"]["status"] in ("ok", "insufficient") and out["lead_lag_m1"]["status"] == "ok"
    assert not out["lead_lag_m1"]["significant"]  # independent simulated indices
    with TestClient(app) as cl:
        assert cl.get("/api/hunter").json()["hunter"]["symbols"]["TB"]["display_name"] == "Test TB"
        assert cl.post("/api/jobs/hunter").json()["queued"] is True


def test_lead_lag_minute_grid_no_false_links():
    """Regression: on minute-stamped trains, independent indices must not look linked at lag 0."""
    rng = np.random.default_rng(12)
    grid = 1_699_920_000 + np.arange(7200) * 60
    A, B = grid[rng.random(7200) < 0.2], grid[rng.random(7200) < 0.2]
    assert not H.lead_lag({"A": A, "B": B}, lags=(0, 60, 120), resolution=60)["significant"]
    B2 = np.union1d(B, A[rng.random(len(A)) < 0.3])  # B shares 30% of A's minutes
    assert H.lead_lag({"A": A, "B": B2}, lags=(0, 60, 120), resolution=60)["significant"]


def _series_from_spikes(n: int, spike_idx: np.ndarray, direction: int, seed: int, sigma: float = 1e-4):
    rng = np.random.default_rng(seed)
    r = rng.normal(-0.2 * sigma * direction, sigma, n)
    r[spike_idx] = direction * rng.uniform(40, 160, len(spike_idx)) * sigma
    return 5000 * np.exp(np.cumsum(r))


def test_lab_wide_controls(engine):
    """Whole lab, one run: random indices stay silent under lab-wide FDR, while a planted quota on one index
    and a 3-second echo between two others are still found."""
    rng = np.random.default_rng(20)
    now = int(time.time())
    n = 2 * 86400
    ep = now - n + np.arange(n)
    a_sp = np.sort(rng.choice(n - 10, n // 400, replace=False))
    b_sp = np.union1d(np.sort(rng.choice(n - 10, n // 400, replace=False)), a_sp[rng.random(len(a_sp)) < 0.5] + 3)
    q_sp = np.arange(0, n - 400, 400) + rng.integers(0, 400, (n - 400) // 400 + 1)[: len(np.arange(0, n - 400, 400))]
    series = {"RA": (a_sp, 1), "RB": (b_sp, 1), "RQ": (q_sp, -1)}
    for k in range(3):
        series[f"RN{k}"] = (np.sort(rng.choice(n, n // 400, replace=False)), 1)
    for k, (sym, (sp, d)) in enumerate(series.items()):
        db.upsert(engine, db.symbols, {"symbol": sym, "display_name": sym, "family": "boom", "n": 400, "direction": d,
                                       "available": True}, ["symbol"])
        q = _series_from_spikes(n, sp, d, 30 + k)
        db.insert_ignore(engine, db.ticks, [{"symbol": sym, "epoch": int(e), "quote": float(v)} for e, v in zip(ep, q)])
    out = H.run_hunter(engine, persist=False)
    assert out["multiple_testing"]["hypotheses"] > 200
    assert out["symbols"]["RQ"]["ticks"]["dispersion"]["verdict"].startswith("quota-like")
    links = {(s["leader"], s["follower"]) for s in out["lead_lag_ticks"]["significant"]}
    assert ("RA", "RB") in links and all(set(link) == {"RA", "RB"} for link in links)
    for sym in ("RA", "RN0", "RN1", "RN2"):
        assert out["symbols"][sym]["ticks"]["dispersion"]["verdict"].startswith("consistent")
        assert not out["symbols"][sym]["ticks"]["randomness"]["directional_structure"]
