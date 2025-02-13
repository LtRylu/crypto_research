"""OnChainMind-style indicators reverse-engineered from their public articles.

All signals operate on BTC daily close only. Each has a clear documented
source claim (see OCM_INDICATORS_FROM_ARTICLES.md). We test each
independently with the same rigor as the rest of the project: bootstrap
CI, permutation, year-by-year, multi-cut.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

from .statistics import ANN


# ----------------------------------------------------------------------
# 1) Z-Score Probability Waves
# ----------------------------------------------------------------------
def zscore_signal(close: pd.Series,
                  lookback: int = 365,
                  enter_z: float = -1.5,
                  exit_z: float = 0.0,
                  flicker: bool = False) -> pd.Series:
    """Z-score of log-price vs trailing mean.

    OCM's claim:
    - Buy at deep red zones (z < ~-1.5σ, more extreme = -3σ) → 97% prob
      of profit at 12-month horizon
    - "First green flicker" variant (z crosses up through -1σ) → 77% win
      rate, avg ~230% 12-month return

    `flicker=False`: long while z < enter_z, exit when z > exit_z.
    `flicker=True`: long when z crosses UP through enter_z, hold for 365d.
    """
    log_p = np.log(close)
    rolling = log_p.rolling(lookback, min_periods=lookback // 2)
    mean = rolling.mean()
    std = rolling.std()
    z = (log_p - mean) / std

    pos = pd.Series(0.0, index=close.index)
    if flicker:
        prev = z.shift(1)
        crossed_up = (prev <= enter_z) & (z > enter_z)
        for i in range(len(close)):
            if crossed_up.iloc[i] if not pd.isna(crossed_up.iloc[i]) else False:
                end = min(i + 365, len(close))
                pos.iloc[i:end] = 1.0
        return pos

    state = 0
    zv = z.values
    for i in range(len(close)):
        if pd.isna(zv[i]):
            continue
        if state == 0 and zv[i] < enter_z:
            state = 1
        elif state == 1 and zv[i] > exit_z:
            state = 0
        pos.iloc[i] = state
    return pos


# ----------------------------------------------------------------------
# 2) 200-Week Moving Average Anchor
# ----------------------------------------------------------------------
def wma200_anchor_signal(close: pd.Series,
                         band_pct: float = 0.10) -> pd.Series:
    """OCM: "Buying near the 200-week historically delivers forward
    CAGRs of 40-70%."

    Position:
        +1 (long) when price is at or below 200wma * (1 + band_pct)
         0 when price is far above
    """
    wma = close.rolling(1400).mean()  # 200 weeks * 7 days
    threshold = wma * (1 + band_pct)
    pos = (close <= threshold).astype(float)
    return pos.fillna(0)


# ----------------------------------------------------------------------
# 3) Yearly MA Regime Divider
# ----------------------------------------------------------------------
def yearly_ma_regime_signal(close: pd.Series, lookback: int = 365
                             ) -> pd.Series:
    """OCM: 365-day MA cleanly separates bullish vs bearish regimes.
    Long when price > 365d MA, flat otherwise."""
    ma = close.rolling(lookback).mean()
    return (close > ma).astype(float).fillna(0)


# ----------------------------------------------------------------------
# 4) Power Law / Log-Growth Curve Deviation
# ----------------------------------------------------------------------
def power_law_signal(close: pd.Series,
                     genesis: str = "2010-07-18",
                     enter_dev: float = -0.5,
                     exit_dev: float = 0.5,
                     min_history_days: int = 365 * 3) -> pd.Series:
    """Fit log-log regression on the FULL trailing history at each point
    (walk-forward, no look-ahead): log(price) ~ a + b*log(days).
    Long when actual log-price is `enter_dev` log-units below the fit.

    OCM: "This logarithmic growth line traces every cycle, mania, bear,
    consolidation, cleanly through the middle."
    """
    days_since = (close.index - pd.Timestamp(genesis)).days.values
    log_days = np.log(np.maximum(days_since, 1))
    log_price = np.log(close.values)

    pos = np.zeros(len(close))
    state = 0
    deviations = np.full(len(close), np.nan)
    for i in range(min_history_days, len(close)):
        x = log_days[:i + 1]
        y = log_price[:i + 1]
        # Walk-forward fit on data up to and including time i
        b, a = np.polyfit(x, y, 1)
        fitted = a + b * log_days[i]
        dev = log_price[i] - fitted  # in log units
        deviations[i] = dev
        if state == 0 and dev < enter_dev:
            state = 1
        elif state == 1 and dev > exit_dev:
            state = 0
        pos[i] = state
    return pd.Series(pos, index=close.index, name="power_law_signal")


# ----------------------------------------------------------------------
# 5) Volatility Compression "Loaded Spring"
# ----------------------------------------------------------------------
def volatility_compression_signal(close: pd.Series,
                                   short_vol: int = 7,
                                   long_vol: int = 90,
                                   compression_pct: float = 0.20,
                                   ) -> pd.Series:
    """Long when realized vol is in the bottom `compression_pct` of its
    rolling history. The "spring" expects a move; in absence of direction,
    we lean long given crypto's positive long-run drift.

    OCM: "Compressed volatility acts like a spring being loaded; the
    energy eventually releases violently."
    """
    log_ret = np.log(close).diff()
    short_v = log_ret.rolling(short_vol).std() * np.sqrt(ANN)
    # Percentile rank within rolling 2-yr window
    rank = short_v.rolling(365 * 2, min_periods=180).apply(
        lambda x: x.rank(pct=True).iloc[-1], raw=False)
    pos = (rank < compression_pct).astype(float)
    return pos.fillna(0)


# ----------------------------------------------------------------------
# 6) Volatility Directional Bias (VDB)
# ----------------------------------------------------------------------
def vdb_signal(close: pd.Series, lookback: int = 30) -> pd.Series:
    """Ratio of upside vol to downside vol. Long when bullish bias.

    OCM: "When directional bias flips and holds, it usually remains
    consistent for a month or two before mean reversion."

    Compute upside as std of max(0,ret) and downside as std of min(0,ret)
    so we always have data to compute std (no NaN windows).
    """
    log_ret = np.log(close).diff()
    up_vol = log_ret.clip(lower=0).rolling(lookback).std()
    dn_vol = log_ret.clip(upper=0).rolling(lookback).std()
    vdb = up_vol / dn_vol.replace(0, np.nan)
    return (vdb > 1.0).astype(float).fillna(0)


# ----------------------------------------------------------------------
# 7) Composite Consolidation/Breakout Score
# ----------------------------------------------------------------------
def consolidation_breakout_score(close: pd.Series,
                                  high: pd.Series | None = None,
                                  low: pd.Series | None = None) -> pd.Series:
    """Returns a 0-1 score where lower = consolidation, higher = breakout.

    Components:
    - Volatility Ratio (7d / 90d)
    - Range Compression (10d mean H-L / 90d mean H-L)
    - Bollinger Band Squeeze (band width vs 90d avg)
    - Directional Clarity (|10d cumulative ret| / 10d sum of |daily ret|)
    """
    log_ret = np.log(close).diff()

    vol_ratio = (log_ret.rolling(7).std() /
                 log_ret.rolling(90).std()).clip(0, 3) / 3.0

    if high is not None and low is not None:
        rng = (high - low) / close
        rng_compression = rng.rolling(10).mean() / rng.rolling(90).mean()
        rng_compression = (1.0 - rng_compression.clip(0, 2) / 2.0)
    else:
        rng_compression = pd.Series(0.0, index=close.index)

    bb_width = (close.rolling(20).std() / close.rolling(20).mean())
    bb_avg = bb_width.rolling(90).mean()
    bb_squeeze = (1.0 - (bb_width / bb_avg).clip(0, 2) / 2.0)

    dir_clarity = (log_ret.rolling(10).sum().abs() /
                   log_ret.abs().rolling(10).sum()).clip(0, 1)

    score = (vol_ratio + (1 - rng_compression) + (1 - bb_squeeze)
             + dir_clarity) / 4.0
    return score


def consolidation_breakout_signal(close: pd.Series,
                                   high: pd.Series | None = None,
                                   low: pd.Series | None = None,
                                   ) -> pd.Series:
    """Long during BREAKOUT phases (high score) AND when 200d trend up,
    flat during consolidation OR downtrend.
    """
    score = consolidation_breakout_score(close, high, low)
    ma200 = close.rolling(200).mean()
    breakout = score > 0.6
    uptrend = close > ma200
    return (breakout & uptrend).astype(float).fillna(0)
