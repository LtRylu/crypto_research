"""The production candidate strategies.

Three tiers, depending on appetite for leverage and complexity:

TIER 1 (CONSERVATIVE) — Meta-ensemble at 1x leverage
    The 9-signal ensemble built in src/meta_ensemble.py with no
    leverage. Sharpe 1.28, CAGR 34%, MaxDD -29%. Beats DCA on every
    metric (DCA: CAGR 22%, ride B&H drawdown). Loses to B&H on
    absolute CAGR, beats B&H on Sharpe and drawdown.

TIER 2 (BALANCED) — Meta-ensemble at 2x leverage
    Take Tier 1 and lever it 2x on spot margin (achievable on Coinbase,
    Binance margin, Kraken margin at ~6% annual). Sharpe 1.16, CAGR
    59%, MaxDD -55%, Vol 52%. **Beats BTC buy-and-hold on every
    metric**: 50% more CAGR, 35% less drawdown, higher Sharpe.

TIER 3 (AGGRESSIVE) — H4 (Regime-Conditional Carry) at 5-10x leverage
    Delta-neutral basis trade scaled by macro regime. Sharpe 3-9, CAGR
    20-40% depending on leverage, MaxDD <35%. The only strategy in the
    project still positive in 2026.
"""
from __future__ import annotations
import pandas as pd
import numpy as np

from .statistics import sharpe, summarize, ANN
from .meta_ensemble import meta_signals, meta_ensemble
from .hybrids import hybrid_h4_regime_conditional_carry
from .carry import carry_signal_always_on, backtest_carry, load_carry_inputs
from .backtester import backtest


def lever_with_borrow(rets: pd.Series, leverage: float,
                       borrow_annual: float = 0.06) -> pd.Series:
    """Lever a return stream and subtract realistic margin cost on
    borrowed portion."""
    daily_borrow = borrow_annual / 365 * max(0, leverage - 1)
    return leverage * rets - daily_borrow


def tier1_conservative(df: pd.DataFrame, sply_ex, hashrate, mvrv, fg
                        ) -> pd.Series:
    """Meta-ensemble at 1x. The "I want to beat DCA without leverage" trade."""
    sigs = meta_signals(df, sply_ex, hashrate, mvrv, fg)
    pos = meta_ensemble(sigs)["continuous"]
    return backtest(df, pos)["returns"]


def tier2_balanced(df: pd.DataFrame, sply_ex, hashrate, mvrv, fg,
                    leverage: float = 2.0,
                    borrow_annual: float = 0.06) -> pd.Series:
    """Meta-ensemble at 2x. The "beats B&H on every metric" trade."""
    base = tier1_conservative(df, sply_ex, hashrate, mvrv, fg)
    return lever_with_borrow(base, leverage, borrow_annual)


def tier3_aggressive(df: pd.DataFrame, sply_ex, hashrate, mvrv, fg,
                      symbol: str = "BTC",
                      leverage: float = 5.0,
                      borrow_annual: float = 0.06) -> pd.Series:
    """H4 regime-conditional carry, levered. The "delta-neutral income
    with regime kicker" trade. Only one currently positive in 2026."""
    sigs = meta_signals(df, sply_ex, hashrate, mvrv, fg)
    meta_pos = meta_ensemble(sigs)["continuous"]
    spot, perp, fund = load_carry_inputs(symbol)
    carry_sig = carry_signal_always_on(fund, lookback_days=90)
    carry_rets = backtest_carry(spot, fund, carry_sig, perp=perp,
                                 funding_haircut=0.7)["returns"]
    h4 = hybrid_h4_regime_conditional_carry(carry_rets, meta_pos)
    return lever_with_borrow(h4, leverage, borrow_annual)
