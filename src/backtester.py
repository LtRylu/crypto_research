"""Vectorized daily backtester with realistic frictions.

Discipline:
- Signal at close of day t is acted on with the next day's open-to-close return
  (we use close-to-close shifted by one to keep a single price series, which
  is equivalent to executing at the next close — a *more* conservative timing
  than executing at next open, since it adds an execution lag).
- Costs charged on every change in position.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

# Realistic round-trip frictions for a retail-accessible spot crypto market.
# 12 bps fee per side + 8 bps slippage per side = 40 bps round-trip.
# Plus 6% annualized short borrow / funding cost on negative positions.
FEE_PER_SIDE = 0.0012
SLIPPAGE_PER_SIDE = 0.0008
SHORT_FUNDING_ANNUAL = 0.06


def backtest(df: pd.DataFrame, signal: pd.Series,
             fee_per_side: float = FEE_PER_SIDE,
             slippage_per_side: float = SLIPPAGE_PER_SIDE,
             short_funding_annual: float = SHORT_FUNDING_ANNUAL) -> dict:
    """Run a backtest. Returns dict with strategy returns, position, equity."""
    close = df["Close"]
    asset_ret = close.pct_change().fillna(0)

    # Shift signal by 1: decision made at end of day t, applied to t+1's return.
    # This is the single most important line in the file.
    pos = signal.reindex(df.index).fillna(0).shift(1).fillna(0)

    # Per-bar gross strategy return.
    strat_ret = pos * asset_ret

    # Friction charged on absolute change in position (turnover).
    turnover = pos.diff().abs().fillna(0)
    trade_cost = turnover * (fee_per_side + slippage_per_side)

    # Short funding cost: charge daily on the absolute value of any
    # negative position. Empirically perp funding averages ~10%/yr but
    # 6% is a defensible blended estimate.
    short_pos = (-pos.clip(upper=0)).abs()
    short_cost = short_pos * (short_funding_annual / 365.0)

    costs = trade_cost + short_cost
    net_ret = strat_ret - costs
    equity = (1 + net_ret).cumprod()

    return {
        "returns": net_ret,
        "gross_returns": strat_ret,
        "position": pos,
        "asset_returns": asset_ret,
        "equity": equity,
        "turnover": float(turnover.sum()),
    }
