"""Long-history (1-minute) research track: data assembly, detection accuracy vs ticks, and statistical
controls (TEST data only). Months of Deriv M1 candles + ~1 day of ticks mirrors the real deployment."""
import time

import numpy as np
import pytest

from app import db
from app.config import settings
from app.research import metrics as M
from app.research.arena import run_arena
from app.research.candles import build_candles
from app.research.m1track import load_minute_series, m1_research
from app.research.train import train_symbol
from tests.sim import simulate

DAYS = 12


def _world(tmp_path_factory, memoryless: bool, seed: int):
    path = tmp_path_factory.mktemp("m1") / "m1.db"
    eng = db.make_engine(f"sqlite:///{path}")
    ep, q, _ = simulate(n=DAYS * 86400, mean_gap=300, memoryless=memoryless, seed=seed,
                        start_epoch=int(time.time()) - DAYS * 86400)
    c = build_candles(ep, q, 60)
    db.insert_ignore(eng, db.candles_native, [{"symbol": "X", "granularity": 60, "epoch": int(r.time), "open": r.open,
                                               "high": r.high, "low": r.low, "close": r.close} for r in c.itertuples()])
    db.insert_ignore(eng, db.ticks, [{"symbol": "X", "epoch": int(e), "quote": float(v)}
                                     for e, v in zip(ep[-86400:], q[-86400:])])
    return eng


@pytest.fixture(scope="module")
def random_world(tmp_path_factory):
    return _world(tmp_path_factory, True, 60)


@pytest.fixture(scope="module")
def planted_world(tmp_path_factory):
    return _world(tmp_path_factory, False, 61)


def test_minute_series_merges_native_and_tick_built(engine):
    ep, q, _ = simulate(n=3 * 3600 + 30, mean_gap=300, seed=62, start_epoch=1_800_000_000 - (1_800_000_000 % 60))
    c = build_candles(ep, q, 60)
    db.insert_ignore(engine, db.candles_native, [{"symbol": "Y", "granularity": 60, "epoch": int(r.time), "open": r.open,
                                                  "high": r.high, "low": r.low, "close": r.close * 1.001}  # marked
                                                 for r in c.itertuples()])
    db.insert_ignore(engine, db.ticks, [{"symbol": "Y", "epoch": int(e), "quote": float(v)}
                                        for e, v in zip(ep[-3600:], q[-3600:])])
    m_ep, m_q, info = load_minute_series("Y", engine)
    assert info["native"] == len(c)
    assert np.all(np.diff(m_ep) == 60)                       # one bar per minute, keyed by close time
    tick_part = m_ep - 60 >= (ep[-3600] // 60) * 60  # the first tick-built minute starts before the first tick
    assert np.allclose(m_q[tick_part][:-1], c.set_index("time").loc[m_ep[tick_part][:-1] - 60, "close"].to_numpy())
    assert np.allclose(m_q[~tick_part], c["close"].to_numpy()[:(~tick_part).sum()] * 1.001)  # native elsewhere


def test_negative_control_research(random_world):
    r = m1_research("X", 1, random_world, persist=True)
    assert r["status"] == "ok" and r["resolution"] == "M1" and r["source"]["days"] > DAYS - 1
    assert r["interarrival"]["consistent_with_memoryless"] is True
    assert r["patterns"]["n_robust"] == 0
    chk = r["detection_check"]
    assert chk["status"] == "ok" and chk["precision"] > 0.95 and chk["recall"] > 0.8
    assert {p["horizon"] for p in r["power"]} >= {"1m", "5m", "15m"}
    stored = db.exec_sql("SELECT COUNT(*) AS n FROM research WHERE symbol='X@M1'", engine=random_world)[0]["n"]
    assert stored == 1


def test_positive_control_research(planted_world):
    r = m1_research("X", 1, planted_world, persist=False)
    assert r["interarrival"]["consistent_with_memoryless"] is False
    assert r["patterns"]["n_robust"] > 0


def test_arena_controls(random_world, planted_world):
    for eng, expect_confirmed in ((random_world, False), (planted_world, True)):
        ep, q, _ = load_minute_series("X", eng)
        a = run_arena("X@M1", 1, ep, q, persist=False, horizons=["1m", "5m"], timeframes=["M5", "M15"],
                      k=settings.spike_k_m1)
        confirmed = sum(h["test_confirmed"] for h in a["horizons"].values())
        assert (confirmed > 0) == expect_confirmed, a["horizons"]


def test_models_not_approved_on_random_minutes(random_world):
    ep, q, _ = load_minute_series("X", random_world)
    out = train_symbol("X@M1", 1, engine=random_world, horizons=["1m", "5m"], epochs=ep, quotes=q,
                       timeframes=["M5", "M15"], k=settings.spike_k_m1, persist=False,
                       model_names=["logistic_regression", "lightgbm", "discrete_hazard"])
    for key, h in out["horizons"].items():
        assert h["status"] == "ok" and h["approved"] is False, (key, h.get("acceptance"))


def test_power_analysis():
    assert M.min_detectable_lift(0.1, 4000) < M.min_detectable_lift(0.1, 400) < M.min_detectable_lift(0.1, 40)
    assert M.trials_needed(0.1, 2.0) < M.trials_needed(0.1, 1.2)
    t = M.power_table(1 / 300, 86400, 1.0, [("1m", "sec", 60), ("100t", "tick", 100)])
    assert all(r["min_detectable_lift"] > 1 and r["days_needed_for_target"] > 0 for r in t)
