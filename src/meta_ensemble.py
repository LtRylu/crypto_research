"""Meta-ensemble combining all validated signals across categories.

Categories (each contributes one or more votes):
  Macro regime:     Yearly MA, Power Law deviation
  Statistical:      Z-Score flicker, MVRV percentile
  Vol regime:       VDB, Consolidation Breakout
  On-chain:         Exchange Supply Drop, Hash Ribbons
  Sentiment:        F&G Cadence

Each signal returns 0 or 1; the meta-ensemble averages all into a
position weight ∈ [0, 1]. We test continuous (proportional sizing)
and binary (majority threshold) variants.

The hypothesis: the more independent categories agree, the higher
the conviction, and the more position the strategy should take.
"""
from __future__ import annotations
import pandas as pd
import numpy as np

from .onchain_signals import (mvrv_percentile_signal,
                                exchange_supply_signal,
                                hash_ribbons_signal)
from .ocm_signals import (zscore_signal, wma200_anchor_signal,
                            yearly_ma_regime_signal, power_law_signal,
                            vdb_signal, consolidation_breakout_signal)
from .regime_classifier import fg_cadence_signal


def meta_signals(df: pd.DataFrame, sply_ex: pd.Series,
                 hashrate: pd.Series, mvrv: pd.Series,
                 fg: pd.Series) -> dict[str, pd.Series]:
    """Compute all 9 validated signals on a single dataset.

    df must have 'Close' (and ideally High/Low) and a date index.
    """
    close = df["Close"]
    high = df.get("High", close)
    low = df.get("Low", close)

    raw = {
        "yearly_ma":         yearly_ma_regime_signal(close, 365),
        "power_law":         power_law_signal(close, enter_dev=-0.5, exit_dev=0.5),
        "zscore_flicker":    zscore_signal(close, 365, -1.5, 0.0, flicker=True),
        "mvrv_pctile":       mvrv_percentile_signal(mvrv, 0.30, 0.85),
        "vdb":               vdb_signal(close, 30),
        "cons_breakout":     consolidation_breakout_signal(close, high, low),
        "exchange_supply":   exchange_supply_signal(sply_ex, 90, -0.05),
        "hash_ribbons":      hash_ribbons_signal(hashrate, 30, 60),
        "fg_cadence":        fg_cadence_signal(fg, close) if len(fg) else
                              pd.Series(0.0, index=close.index),
    }
    # Reindex all to df's index, fill missing with 0
    return {k: v.reindex(close.index).fillna(0) for k, v in raw.items()}


def meta_ensemble(signals: dict[str, pd.Series]) -> dict:
    """Combine signal dict into both continuous and binary majority votes."""
    df = pd.DataFrame(signals)
    consensus = df.mean(axis=1)
    binary_majority = (consensus >= 0.5).astype(float)
    binary_supermajority = (consensus >= 0.66).astype(float)
    return {
        "continuous": consensus,
        "majority":   binary_majority,
        "super":      binary_supermajority,
        "n_signals":  df.shape[1],
        "votes_df":   df,
    }
