"""Multi-asset backtester for cross-sectional strategies.

Cross-sectional momentum (Asness, Moskowitz, Pedersen 2013, "Value and
Momentum Everywhere") is one of the most-replicated effects in finance.
It says: in any cross-section of assets, the top-N momentum names tend to
outperform the bottom-N over the next period. Crucially, it generates
returns that are largely uncorrelated with the *level* of the market —
which is the exact diversifier we want against directional strategies
that just ride BTC's drift.

This file implements both the multi-asset backtester and the strategy.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

from .backtester import FEE_PER_SIDE, SLIPPAGE_PER_SIDE, SHORT_FUNDING_ANNUAL


def align_assets(dfs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Build a wide frame of close prices, aligned on common dates."""
    closes = {sym: df["Close"] for sym, df in dfs.items()}
    return pd.DataFrame(closes).dropna()


def cross_sectional_momentum(closes: pd.DataFrame, lookback: int = 90,
                             long_only: bool = False,
                             top_n: int | None = None) -> pd.DataFrame:
    """Long the top-N momentum names, short the bottom-N (long_only=False)
    or just long the top-N (long_only=True). Equal-weight within each leg,
    weekly rebalanced. With multiple assets, this is a proper cross-sectional
    long-short portfolio whose beta to any single asset is ~0.

    Default top_n: max(1, N // 3) — top third long, bottom third short.
    """
    n_assets = closes.shape[1]
    if top_n is None:
        top_n = max(1, n_assets // 3)

    past = closes.pct_change(lookback)
    rank = past.rank(axis=1, method="first", ascending=False)  # 1 = winner

    pos = pd.DataFrame(0.0, index=closes.index, columns=closes.columns)
    # Top-N go long with equal weight
    long_mask = rank <= top_n
    long_w = 1.0 / top_n
    pos = pos.where(~long_mask, long_w)

    if not long_only:
        # Bottom-N go short with equal weight
        short_mask = rank > (n_assets - top_n)
        short_w = -1.0 / top_n
        pos = pos.where(~short_mask, short_w)
        # Halve weights so total gross exposure is 1.0 (long $0.5 / short $0.5)
        pos = pos / 2.0

    # Weekly rebalance
    weekly_idx = closes.resample("W-FRI").last().index
    pos_weekly = pos.reindex(weekly_idx, method="ffill")
    return pos_weekly.reindex(closes.index, method="ffill").fillna(0)


def backtest_multi(closes: pd.DataFrame, positions: pd.DataFrame,
                   fee_per_side: float = FEE_PER_SIDE,
                   slippage_per_side: float = SLIPPAGE_PER_SIDE,
                   short_funding_annual: float = SHORT_FUNDING_ANNUAL) -> dict:
    """Backtest a multi-asset position frame. positions[t, asset] = weight.
    Returns equity curve and per-asset attribution. Charges short funding
    on negative positions (per asset) at short_funding_annual / 365 daily."""
    rets = closes.pct_change().fillna(0)
    pos_lag = positions.shift(1).fillna(0)  # avoid look-ahead
    gross = (pos_lag * rets).sum(axis=1)
    turnover = pos_lag.diff().abs().sum(axis=1).fillna(0)
    trade_cost = turnover * (fee_per_side + slippage_per_side)
    short_exposure = (-pos_lag.clip(upper=0)).abs().sum(axis=1)
    short_cost = short_exposure * (short_funding_annual / 365.0)
    cost = trade_cost + short_cost
    net = gross - cost
    equity = (1 + net).cumprod()
    return {
        "returns": net,
        "gross_returns": gross,
        "position_total": pos_lag.abs().sum(axis=1),
        "equity": equity,
        "turnover": float(turnover.sum()),
    }
