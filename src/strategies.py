"""Signal generators. Each returns a position series in {-1, 0, +1} or float
for vol-targeted variants.

CRITICAL: All signals are computed on data up to and including time t, but
applied to the return from t to t+1 in the backtester. Look-ahead is the
single most common source of fake alpha — keep this discipline.
"""
from __future__ import annotations
import numpy as np
import pandas as pd


def buy_and_hold(df: pd.DataFrame) -> pd.Series:
    return pd.Series(1.0, index=df.index)


def time_series_momentum(df: pd.DataFrame, lookback: int = 90,
                         long_only: bool = True) -> pd.Series:
    """Sign of the past `lookback`-day return. Classic Moskowitz/Ooi/Pedersen
    style momentum, the most-replicated finding in cross-asset research."""
    close = df["Close"]
    past_ret = close.pct_change(lookback)
    sig = np.sign(past_ret)
    if long_only:
        sig = sig.clip(lower=0)
    return sig.fillna(0.0)


def ma_crossover(df: pd.DataFrame, fast: int = 20, slow: int = 100,
                 long_only: bool = True) -> pd.Series:
    close = df["Close"]
    f = close.rolling(fast).mean()
    s = close.rolling(slow).mean()
    sig = np.sign(f - s)
    if long_only:
        sig = sig.clip(lower=0)
    return sig.fillna(0.0)


def donchian_breakout(df: pd.DataFrame, lookback: int = 55,
                      exit_lookback: int = 20,
                      long_only: bool = True) -> pd.Series:
    """Turtle-style: long on N-day high breakout, exit on M-day low.
    Symmetric on the short side if long_only=False."""
    high = df["High"]
    low = df["Low"]
    close = df["Close"]
    upper = high.shift(1).rolling(lookback).max()
    lower = low.shift(1).rolling(lookback).min()
    exit_up = high.shift(1).rolling(exit_lookback).max()
    exit_dn = low.shift(1).rolling(exit_lookback).min()

    pos = np.zeros(len(df))
    state = 0
    c = close.values
    up = upper.values
    dn = lower.values
    eu = exit_up.values
    ed = exit_dn.values
    for i in range(len(df)):
        if np.isnan(up[i]) or np.isnan(dn[i]):
            continue
        if state == 0:
            if c[i] > up[i]:
                state = 1
            elif (not long_only) and c[i] < dn[i]:
                state = -1
        elif state == 1:
            if c[i] < ed[i]:
                state = 0
        elif state == -1:
            if c[i] > eu[i]:
                state = 0
        pos[i] = state
    return pd.Series(pos, index=df.index)


def mean_reversion_zscore(df: pd.DataFrame, lookback: int = 20,
                          entry_z: float = 1.5, exit_z: float = 0.25,
                          long_only: bool = True) -> pd.Series:
    """Long when z-score of close vs rolling mean drops below -entry_z; flat
    when |z| < exit_z. The classic 'fade overreactions' play."""
    close = df["Close"]
    m = close.rolling(lookback).mean()
    s = close.rolling(lookback).std()
    z = (close - m) / s

    pos = np.zeros(len(df))
    state = 0
    zv = z.values
    for i in range(len(df)):
        if np.isnan(zv[i]):
            continue
        if state == 0:
            if zv[i] < -entry_z:
                state = 1
            elif (not long_only) and zv[i] > entry_z:
                state = -1
        elif state == 1 and zv[i] > -exit_z:
            state = 0
        elif state == -1 and zv[i] < exit_z:
            state = 0
        pos[i] = state
    return pd.Series(pos, index=df.index)


def vol_targeted(signal: pd.Series, returns: pd.Series,
                 target_vol: float = 0.50, lookback: int = 30,
                 max_leverage: float = 1.5) -> pd.Series:
    """Scale a {-1,0,1} signal so realized vol targets `target_vol` annualized.
    Caps leverage to keep results honest (no infinite leverage on quiet days)."""
    realized = returns.rolling(lookback).std() * np.sqrt(365)
    scale = (target_vol / realized).clip(upper=max_leverage).fillna(0)
    return signal * scale


def _weekly_hold(daily_signal: pd.Series) -> pd.Series:
    """Resample to weekly: take the signal at each Friday close and hold
    constant through the next week. This dramatically reduces turnover
    and the resulting friction drag, and reflects realistic execution."""
    weekly_idx = daily_signal.resample("W-FRI").last().index
    weekly = daily_signal.reindex(weekly_idx, method="ffill")
    return weekly.reindex(daily_signal.index, method="ffill").fillna(0)


def vol_managed_long(df: pd.DataFrame, target_vol: float = 0.40,
                     lookback: int = 30, max_leverage: float = 1.5
                     ) -> pd.Series:
    """Long-only with position size = target_vol / realized_vol.
    Moreira & Muir (2017) showed this beats buy-and-hold on Sharpe in
    equities by ~2pp. Theoretical basis: Merton's optimal portfolio under
    mean-variance utility is mu/(gamma*sigma^2), i.e. inversely
    proportional to variance. In high-vol regimes you SHOULD hold less.
    Rebalanced weekly to keep turnover realistic."""
    rets = df["Close"].pct_change()
    realized = rets.rolling(lookback).std() * np.sqrt(365)
    scale = (target_vol / realized).clip(upper=max_leverage)
    return _weekly_hold(scale.fillna(0))


def vol_scaled_tsmom(df: pd.DataFrame, lookback: int = 90,
                     target_vol: float = 0.40, vol_lookback: int = 30,
                     max_leverage: float = 1.5) -> pd.Series:
    """TS momentum + vol scaling. The two effects are well-documented to
    stack: momentum tells you the *direction*, vol scaling tells you the
    *size*. Long-only here so we don't fight the long-run drift in crypto.
    Rebalanced weekly."""
    rets = df["Close"].pct_change()
    past = df["Close"].pct_change(lookback)
    sig = (past > 0).astype(float)
    realized = rets.rolling(vol_lookback).std() * np.sqrt(365)
    scale = (target_vol / realized).clip(upper=max_leverage)
    return _weekly_hold((sig * scale).fillna(0))


def slow_trend_monthly(df: pd.DataFrame, ma_window: int = 200) -> pd.Series:
    """Long when monthly close > N-day MA, flat otherwise. Monthly rebalance
    gives much lower turnover and is harder to overfit than daily timing."""
    close = df["Close"]
    ma = close.rolling(ma_window).mean()
    monthly_idx = close.resample("M").last().index
    raw_sig = (close > ma).astype(float)
    # Hold position constant within month — only update at month-end
    monthly_sig = raw_sig.reindex(monthly_idx, method="ffill")
    daily_sig = monthly_sig.reindex(close.index, method="ffill").fillna(0)
    return daily_sig


def drawdown_conditioned_long(df: pd.DataFrame, ma_window: int = 200,
                              max_dd_threshold: float = -0.20,
                              cooldown_days: int = 30) -> pd.Series:
    """Long when above MA AND not just exited a >threshold drawdown
    (cooldown). Logic: trend filter for direction + drawdown-recency filter
    to avoid catching falling knives. Both effects have empirical support
    independently."""
    close = df["Close"]
    ma = close.rolling(ma_window).mean()
    rolling_peak = close.rolling(ma_window, min_periods=1).max()
    dd = close / rolling_peak - 1
    in_dd = dd <= max_dd_threshold

    # Cooldown: 1 for cooldown_days after each in_dd day
    cooldown = in_dd.rolling(cooldown_days, min_periods=1).max()

    sig = ((close > ma) & (cooldown == 0)).astype(float)
    return sig.fillna(0)


# Strategy registry: name -> (function, default_param_grid).
# Grids are deliberately coarse. Fine grids invite overfitting.
STRATEGIES = {
    "tsmom": (
        time_series_momentum,
        [{"lookback": lb} for lb in (30, 60, 90, 120, 180)],
    ),
    "ma_xover": (
        ma_crossover,
        [{"fast": f, "slow": s}
         for f in (10, 20, 50)
         for s in (50, 100, 200) if s > f * 2],
    ),
    "donchian": (
        donchian_breakout,
        [{"lookback": lb, "exit_lookback": ex}
         for lb in (20, 40, 55, 100)
         for ex in (10, 20) if ex < lb],
    ),
    "meanrev": (
        mean_reversion_zscore,
        [{"lookback": lb, "entry_z": ez, "exit_z": 0.25}
         for lb in (10, 20, 30)
         for ez in (1.0, 1.5, 2.0)],
    ),
    "vol_managed": (
        vol_managed_long,
        [{"target_vol": tv, "lookback": lb}
         for tv in (0.30, 0.40, 0.50)
         for lb in (20, 30, 60)],
    ),
    "vol_tsmom": (
        vol_scaled_tsmom,
        [{"lookback": lb, "target_vol": tv, "vol_lookback": 30}
         for lb in (60, 90, 120)
         for tv in (0.30, 0.40, 0.50)],
    ),
    "slow_trend": (
        slow_trend_monthly,
        [{"ma_window": w} for w in (100, 150, 200, 250)],
    ),
    "dd_long": (
        drawdown_conditioned_long,
        [{"ma_window": ma, "max_dd_threshold": dd, "cooldown_days": cd}
         for ma in (150, 200)
         for dd in (-0.15, -0.20, -0.25)
         for cd in (20, 30, 60)],
    ),
}



