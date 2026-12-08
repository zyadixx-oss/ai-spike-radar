"""Long-history research track on a 1-minute close series.

Deriv serves months of 1-minute candles but only ~1 day of ticks. Every spike leaves a huge 1-minute
candle, so the minute series carries months of spike history. The SAME pipeline (research, arena,
models with purged walk-forward + holdout gate) runs on it; results are stored under "<SYMBOL>@M1".

Caveats (reported, not hidden): two spikes inside one minute count as one; small spikes can hide in
a minute's noise. `detection_check` measures both against tick-level detection on the overlap period.
"""
from __future__ import annotations

import time

import numpy as np

from .. import db
from ..config import settings
from ..config import M1_ARENA_HORIZONS, M1_ARENA_TIMEFRAMES, M1_FEATURE_TIMEFRAMES, M1_HORIZONS, M1_SUFFIX
from .candles import build_candles
from .data import load_ticks, segment_ids
from .spikes import detect, spike_mask


def load_minute_series(symbol: str, engine=None) -> tuple[np.ndarray, np.ndarray, dict]:  # noqa: ANN001
    """Close-time epochs and closes of 1-minute bars: Deriv native M1 candles, overridden by candles built
    from stored ticks where those exist (the last, possibly incomplete, tick-built minute is dropped)."""
    eng = engine or db.get_engine()
    raw = eng.raw_connection()
    try:
        cur = raw.cursor()
        ph = "%s" if eng.dialect.name == "postgresql" else "?"
        cur.execute(f"SELECT epoch, close FROM candles_native WHERE symbol={ph} AND granularity=60 ORDER BY epoch",
                    [symbol])
        native = cur.fetchall()
        cur.close()
    finally:
        raw.close()
    bars = {int(t): float(c) for t, c in native}
    n_native = len(bars)
    ep, q = load_ticks(symbol, engine=eng)
    n_tick_built = 0
    if len(ep) > 1:
        c = build_candles(ep, q, 60)
        c = c[c["avail"] <= int(ep[-1])]  # only complete minutes
        for t, cl in zip(c["time"].to_numpy(), c["close"].to_numpy()):
            bars[int(t)] = float(cl)
        n_tick_built = len(c)
    if not bars:
        return np.empty(0, np.int64), np.empty(0), {"native": 0, "tick_built": 0}
    times = np.array(sorted(bars), dtype=np.int64)
    closes = np.array([bars[t] for t in times])
    return times + 60, closes, {"native": n_native, "tick_built": n_tick_built,
                                "days": float((times[-1] - times[0]) / 86400)}


def detection_check(tick_ep: np.ndarray, tick_q: np.ndarray, m_ep: np.ndarray, m_q: np.ndarray, direction: int,
                    m_threshold: float) -> dict:
    """Agreement between minute-level and tick-level spike detection over the period both cover."""
    if len(tick_ep) < 1000:
        return {"status": "insufficient_overlap"}
    a, b = int(tick_ep[0]) + 60, int(tick_ep[-1])
    td = detect(tick_ep, tick_q, direction)
    tick_minutes = {int(e["epoch"] // 60 * 60) for e in td["events"] if a <= e["epoch"] <= b}
    seg = segment_ids(m_ep)
    mm = spike_mask(m_q, seg, direction, m_threshold, merge=False)
    m_starts = {int(e - 60) for e in m_ep[mm] if a <= e - 60 <= b}
    if not tick_minutes:
        return {"status": "no_tick_spikes_in_overlap"}

    def near(t: int, ref: set) -> bool:
        return t in ref or (t - 60) in ref or (t + 60) in ref
    hit_m = sum(near(t, tick_minutes) for t in m_starts)
    hit_t = sum(near(t, m_starts) for t in tick_minutes)
    return {"status": "ok", "overlap_days": (b - a) / 86400, "tick_spike_minutes": len(tick_minutes),
            "minute_spikes": len(m_starts), "precision": hit_m / len(m_starts) if m_starts else None,
            "recall": hit_t / len(tick_minutes),
            "note": "recall < 1: spikes too small to stand out of a minute's noise, or two spikes in one minute"}


def m1_research(symbol: str, direction: int, engine=None, persist: bool = True) -> dict:  # noqa: ANN001
    from .run import run_research
    eng = engine or db.get_engine()
    ep, q, info = load_minute_series(symbol, eng)
    out = run_research(symbol + M1_SUFFIX, direction, eng, ep, q, persist=False, horizons=M1_HORIZONS,
                       k=settings.spike_k_m1)
    out["resolution"] = "M1"
    out["source"] = info
    if out.get("status") == "ok":
        tep, tq = load_ticks(symbol, engine=eng)
        out["detection_check"] = detection_check(tep, tq, ep, q, direction, out["definition"]["threshold_log_return"])
    if persist:
        with eng.begin() as conn:
            conn.execute(db.research.insert().values(symbol=symbol + M1_SUFFIX, kind="research", created_at=time.time(),
                                                     payload=db.jdump(db.clean_json(out))))
    return out


def m1_train(symbol: str, direction: int, engine=None) -> dict:  # noqa: ANN001
    from .train import train_symbol
    eng = engine or db.get_engine()
    ep, q, _ = load_minute_series(symbol, eng)
    return train_symbol(symbol + M1_SUFFIX, direction, engine=eng, horizons=M1_HORIZONS, epochs=ep, quotes=q,
                        timeframes=M1_FEATURE_TIMEFRAMES, k=settings.spike_k_m1)


def m1_arena(symbol: str, direction: int, engine=None) -> dict:  # noqa: ANN001
    from .arena import run_arena
    eng = engine or db.get_engine()
    ep, q, _ = load_minute_series(symbol, eng)
    return run_arena(symbol + M1_SUFFIX, direction, ep, q, engine=eng, horizons=M1_ARENA_HORIZONS,
                     timeframes=M1_ARENA_TIMEFRAMES, k=settings.spike_k_m1)
