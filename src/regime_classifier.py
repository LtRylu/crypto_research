"""Multi-signal regime classifier.

Each validated signal contributes a vote ∈ {0, 1} for "be long BTC."
The classifier averages votes to produce a position weight ∈ [0, 1].
A 'consensus' threshold determines how many signals must agree before
going long.

Why this might help when individual signals are decaying:
- Each signal has different trade timing → ensemble noise reduction
- A new regime may show up first in one signal then propagate to others
- Position sizing by consensus level is intrinsically defensive

Why it might NOT help:
- All directional signals share macro factor exposure (correlated failures)
- Ensemble can't extract signal from noise — it just averages noise

We test with the same rigor as everything else: bootstrap CI, permutation,
multi-cut, year-by-year.
"""
from __future__ import annotations
import pandas as pd
import numpy as np

from .onchain_signals import (exchange_supply_signal, hash_ribbons_signal)


def fg_cadence_signal(fg: pd.Series, btc_close: pd.Series,
                      cadence_lookback: int = 90,
                      smoothing_window: int = 30,
                      ma_window: int = 200,
                      fg_floor: float = 20.0) -> pd.Series:
    """The OnChainMind F&G Cadence Composite, as a 0/1 signal.

    Long when ALL: smoothed cadence > 0, BTC > MA, F&G > floor.
    Exit immediately when smoothed cadence crosses below 0.
    """
    fg = fg.copy()
    btc_close = btc_close.copy()
    fg.index = pd.to_datetime(fg.index).normalize()
    btc_close.index = pd.to_datetime(btc_close.index).normalize()
    aligned = pd.DataFrame({"fg": fg, "close": btc_close}).dropna()
    cadence = aligned["fg"] - aligned["fg"].shift(cadence_lookback)
    smooth = cadence.rolling(smoothing_window).mean()
    ma = aligned["close"].rolling(ma_window).mean()

    pos = pd.Series(0.0, index=aligned.index)
    state = 0
    sc = smooth.values
    cl = aligned["close"].values
    mv = ma.values
    fv = aligned["fg"].values
    for i in range(1, len(aligned)):
        if pd.isna(sc[i]) or pd.isna(sc[i - 1]) or pd.isna(mv[i]):
            continue
        if state == 0:
            crossed_up = sc[i - 1] <= 0 and sc[i] > 0
            if crossed_up and cl[i] > mv[i] and fv[i] > fg_floor:
                state = 1
        elif state == 1:
            crossed_dn = sc[i - 1] >= 0 and sc[i] < 0
            if crossed_dn:
                state = 0
        pos.iloc[i] = state
    return pos


def regime_classifier(price_df: pd.DataFrame, sply_ex: pd.Series,
                       hashrate: pd.Series, fg: pd.Series,
                       consensus_threshold: float = 0.5) -> dict:
    """Combine validated signals into a regime vote.

    Inputs:
        price_df: DataFrame with at least 'Close' indexed by date
        sply_ex: exchange-held supply (native units)
        hashrate: daily mean hash rate
        fg: Fear & Greed index
        consensus_threshold: minimum vote share to go long (default 0.5)

    Returns dict with per-signal positions, consensus position,
    and the final binary trade signal.
    """
    s_supply = exchange_supply_signal(sply_ex, lookback=90,
                                       entry_drop_pct=-0.05)
    s_hash = hash_ribbons_signal(hashrate, fast=30, slow=60)
    s_fg = fg_cadence_signal(fg, price_df["Close"])

    idx = price_df.index
    s_supply = s_supply.reindex(idx).fillna(0)
    s_hash = s_hash.reindex(idx).fillna(0)
    s_fg = s_fg.reindex(idx).fillna(0)

    consensus = (s_supply + s_hash + s_fg) / 3.0
    binary = (consensus >= consensus_threshold).astype(float)

    return {
        "supply": s_supply,
        "hash": s_hash,
        "fg": s_fg,
        "consensus": consensus,
        "binary_trade": binary,
    }
