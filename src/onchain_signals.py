"""On-chain signal generators for BTC.

Each function returns a daily binary position series (0=cash, 1=long).
All signals are pre-specified (no per-coin tuning) and theoretically
grounded. Each is then independently tested with bootstrap CI +
permutation in run_research's Phase 7.

References used to derive these signals:
- MVRV: Murad Mahmudov & David Puell (2018), "MVRV Z-Score"
- Hash Ribbons: Charles Edwards (Capriole Investments, 2019)
- Exchange supply: Glassnode "Insights" series, multiple
- Yearly Sortino bottom: OnChainMind "3 Rare Signals" (replicated here)
"""
from __future__ import annotations
import numpy as np
import pandas as pd

from .statistics import ANN


def percentile_rank(series: pd.Series, lookback: int = 365 * 4) -> pd.Series:
    """Rolling percentile rank of `series` over `lookback` window."""
    def pct(x):
        return (x.rank(pct=True).iloc[-1])
    return series.rolling(lookback, min_periods=lookback // 2).apply(pct, raw=False)


def mvrv_percentile_signal(mvrv: pd.Series, low_pct: float = 0.30,
                            high_pct: float = 0.85,
                            lookback: int = 365 * 4) -> pd.Series:
    """Long when MVRV percentile rank is below `low_pct` (cheap),
    flat above `high_pct` (expensive). Hysteresis: stays long until
    the high band, then flips.

    OCM's insight: "37% NUPL is only the 32nd percentile" — absolute
    levels mislead; percentile rank against history is the right framing.
    """
    pct = percentile_rank(mvrv, lookback)
    pos = pd.Series(0.0, index=mvrv.index)
    state = 0
    for i in range(len(pct)):
        v = pct.iloc[i]
        if pd.isna(v):
            continue
        if state == 0 and v < low_pct:
            state = 1
        elif state == 1 and v > high_pct:
            state = 0
        pos.iloc[i] = state
    return pos


def exchange_supply_signal(sply_ex: pd.Series,
                            lookback: int = 90,
                            entry_drop_pct: float = -0.05) -> pd.Series:
    """Long when exchange supply (in native units) has decreased by
    `entry_drop_pct` over the trailing `lookback` days. Exits when
    supply has risen back by the same magnitude.

    Logic: coins moving OFF exchanges = HODLers withdrawing for cold
    storage = supply shock = bullish. Coins moving ON = preparing to
    sell = bearish.

    Documented in Glassnode insights repeatedly; one of the cleanest
    "smart money" signals available.
    """
    if len(sply_ex.dropna()) == 0:
        return pd.Series(0.0, index=sply_ex.index)
    pct_change = sply_ex.pct_change(lookback)
    pos = pd.Series(0.0, index=sply_ex.index)
    state = 0
    for i in range(len(pct_change)):
        v = pct_change.iloc[i]
        if pd.isna(v):
            continue
        if state == 0 and v < entry_drop_pct:
            state = 1
        elif state == 1 and v > abs(entry_drop_pct):
            state = 0
        pos.iloc[i] = state
    return pos


def hash_ribbons_signal(hashrate: pd.Series,
                         fast: int = 30, slow: int = 60) -> pd.Series:
    """Long when 30d hash MA crosses ABOVE 60d hash MA after a period
    where it was BELOW. This is the "miner capitulation recovery"
    signal — when miners stop capitulating and hash rate resumes
    growth, the bottom is typically in.

    Charles Edwards (Capriole) backtested this through multiple cycles
    with strong results. See https://capriole.com/hash-ribbons/.
    """
    fast_ma = hashrate.rolling(fast).mean()
    slow_ma = hashrate.rolling(slow).mean()
    diff = fast_ma - slow_ma
    crossed_up = (diff > 0) & (diff.shift(1) <= 0)

    # Long for 90 days after each crossover (typical Hash Ribbons holding period)
    hold_days = 90
    long_state = pd.Series(0.0, index=hashrate.index)
    for i in range(len(hashrate)):
        if crossed_up.iloc[i]:
            end = min(i + hold_days, len(hashrate))
            long_state.iloc[i:end] = 1
    return long_state


def yearly_sortino_signal(close: pd.Series, lookback: int = 365) -> pd.Series:
    """Long when trailing 365-day Sortino ratio of close-to-close
    returns is NEGATIVE (downside vol has dominated → late bear).
    Exit when Sortino crosses back above 0.

    OnChainMind's "3 Rare Signals" featured this as their #1 cycle-
    bottom marker. Sortino is a textbook risk-adjusted metric.
    """
    rets = close.pct_change()
    rolling = rets.rolling(lookback)
    mean_ret = rolling.mean()
    # Downside std: std of returns where return < 0
    def downside_std(x):
        neg = x[x < 0]
        return neg.std() if len(neg) > 1 else np.nan
    downside = rolling.apply(downside_std, raw=False)
    sortino = (mean_ret * np.sqrt(ANN)) / (downside * np.sqrt(ANN))

    # Long when Sortino < 0 (accumulation regime)
    pos = (sortino < 0).astype(float)
    return pos


def oi_top_warning_signal(oi: pd.Series, growth_window: int = 30,
                           threshold_pct: float = 0.40,
                           cooldown_days: int = 14) -> pd.Series:
    """Defensive signal: go to CASH for `cooldown_days` after OI grows
    > threshold_pct over `growth_window`. Otherwise long.

    OnChainMind "Biggest Leverage Flush": "40-60% increase in open
    interest within a month has almost always aligned with local
    price tops."
    """
    growth = oi.pct_change(growth_window)
    warning = growth > threshold_pct
    pos = pd.Series(1.0, index=oi.index)
    cooldown = 0
    for i in range(len(oi)):
        if warning.iloc[i] if not pd.isna(warning.iloc[i]) else False:
            cooldown = cooldown_days
        if cooldown > 0:
            pos.iloc[i] = 0.0
            cooldown -= 1
    return pos
