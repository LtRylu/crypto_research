"""Funding-basis carry strategy.

The trade
---------
Crypto perpetual futures pay/charge a funding rate every hour (Hyperliquid)
or 8 hours (OKX/Binance). When funding > 0, perp longs PAY perp shorts.
Empirically funding has averaged 10-20% annualized POSITIVE across major
coins since 2021 — meaning a continuously-short-perp-and-long-spot trade
collected this premium with near-zero directional exposure.

This is a textbook risk premium: it compensates the cash-rich (lender,
short-perp) for providing leverage to the impatient bull (long-perp,
typically retail).

Why it could persist
--------------------
- Retail strongly prefers long perps to spot for capital efficiency
- Most CEXs cap shorts harder than longs
- Crypto funds and basis traders absorb the supply but with capital limits
- Result: structural imbalance funded by funding

Why it can fail
---------------
- Bear markets flip funding negative for extended stretches (early 2022,
  Oct 2024 dip) — the carry trade pays you to be long-perp + short-spot
  in those windows. Strategy must adapt sign.
- Spot/perp basis can blow out on extreme moves (FTX collapse)
- Counterparty risk on the spot leg (Mt Gox, FTX) is non-zero

Implementation
--------------
Position is +1 (short perp + long spot) when N-day mean funding > entry,
flipped to -1 (long perp + short spot) when mean funding < -entry,
flat otherwise. Daily PnL = funding accrual + spot move - perp move.
Since perp closely tracks spot, the directional component is tiny — the
strategy is primarily harvesting funding.

Costs: trade only when signal flips, charge round-trip cost on both legs.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

from .exchange_data import load_all_funding
from .backtester import FEE_PER_SIDE, SLIPPAGE_PER_SIDE


def _daily_funding(funding_hourly: pd.DataFrame) -> pd.Series:
    """Aggregate hourly funding payments to daily.
    Daily funding cost = sum of hourly rates over the day. (A continuous
    short-perp position pays/receives funding every hour.)"""
    f = funding_hourly["funding_rate"]
    daily = f.resample("D").sum()
    return daily


def carry_signal_always_on(funding_hourly: pd.DataFrame,
                           lookback_days: int = 90) -> pd.Series:
    """The always-on variant: hold the basis trade whenever the trailing
    `lookback_days`-mean of annualized funding has been positive on
    average. No frequent flipping → no cost drag.

    This is empirically the better implementation: threshold rules
    whipsaw in low-funding regimes, while the always-on variant simply
    collects whatever premium is there.
    """
    daily = _daily_funding(funding_hourly)
    annualized = daily * 365
    smoothed = annualized.rolling(lookback_days).mean()
    sig = (smoothed > 0).astype(float)
    return sig


def carry_signal(funding_hourly: pd.DataFrame,
                 lookback_days: int = 7,
                 entry_annual: float = 0.05,
                 exit_annual: float = 0.0,
                 ) -> pd.Series:
    """Generate carry signal at daily frequency.

    +1 → short perp + long spot (collect positive funding)
    -1 → long perp + short spot (collect negative funding)
     0 → flat

    Switches when N-day rolling mean of annualized funding exceeds
    +/- entry_annual; exits to flat below exit_annual.
    """
    daily = _daily_funding(funding_hourly)
    # Convert daily-summed hourly rate to annualized: rate_daily * 365
    annualized = daily * 365
    smoothed = annualized.rolling(lookback_days).mean()

    sig = pd.Series(0.0, index=smoothed.index)
    state = 0
    sv = smoothed.values
    for i in range(len(smoothed)):
        if np.isnan(sv[i]):
            continue
        if state == 0:
            if sv[i] > entry_annual:
                state = 1
            elif sv[i] < -entry_annual:
                state = -1
        elif state == 1 and sv[i] < exit_annual:
            state = 0
        elif state == -1 and sv[i] > -exit_annual:
            state = 0
        sig.iloc[i] = state
    return sig


def backtest_carry(spot: pd.DataFrame, funding_hourly: pd.DataFrame,
                   signal: pd.Series,
                   perp: pd.DataFrame | None = None,
                   fee_per_side: float = FEE_PER_SIDE,
                   slippage_per_side: float = SLIPPAGE_PER_SIDE,
                   funding_haircut: float = 0.7) -> dict:
    """Backtest the funding-carry strategy with full PnL decomposition.

    Position convention:
      pos = +1 → long spot, short perp (collect positive funding)
      pos = -1 → short spot, long perp (collect negative funding)

    Daily PnL =
        funding leg:  pos * sum_of_hourly_funding_today
        price leg:    pos * (spot_return - perp_return)
        cost leg:     turnover * 2 * (fee + slippage)  (two legs per flip)

    The price leg captures basis drift between spot and perp, which is
    the primary risk source the strategy is exposed to (the 'basis blow-up'
    risk that the FTX collapse made famous). Without modeling this we
    overstate Sharpe substantially.
    """
    daily_funding = _daily_funding(funding_hourly)
    # Align signals, funding, spot, perp to a common index
    idx = spot.index.intersection(daily_funding.index)
    if perp is not None:
        idx = idx.intersection(perp.index)

    pos = signal.reindex(idx).fillna(0).shift(1).fillna(0)
    fund = daily_funding.reindex(idx).fillna(0) * funding_haircut
    spot_ret = spot["Close"].reindex(idx).pct_change().fillna(0)

    funding_pnl = pos * fund
    if perp is not None:
        perp_ret = perp["Close"].reindex(idx).pct_change().fillna(0)
        basis_pnl = pos * (spot_ret - perp_ret)
    else:
        basis_pnl = pd.Series(0.0, index=idx)

    turnover = pos.diff().abs().fillna(0)
    cost = turnover * 2.0 * (fee_per_side + slippage_per_side)

    net = funding_pnl + basis_pnl - cost
    equity = (1 + net).cumprod()

    return {
        "returns": net,
        "funding_pnl": funding_pnl,
        "basis_pnl": basis_pnl,
        "position": pos,
        "equity": equity,
        "turnover": float(turnover.sum()),
    }


def load_carry_inputs(symbol: str, refresh: bool = False
                      ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Convenience: returns (spot_daily, perp_daily, funding_hourly).

    Choice of sources:
    - spot + perp: OKX (SAME venue → bar timing is identical, so
      spot_return - perp_return cleanly measures basis drift; no
      cross-exchange timing-mismatch noise)
    - funding: Hyperliquid (3 years of hourly history, vs OKX's 3 months
      public history — used as a PROXY for OKX funding rates)

    Caveat: HL funding has historically run somewhat higher than OKX
    funding (HL is perp-only, more retail leverage). Real-world OKX-
    executed carry would collect ~70-80% of what we model here. Treat
    the resulting Sharpe as an upper bound.
    """
    from .data_loader import fetch, _normalize_dates
    from .exchange_data import fetch_funding_hyperliquid, fetch_swap
    spot = fetch(symbol, refresh=refresh)
    perp = _normalize_dates(fetch_swap(symbol, "1D", refresh=refresh))
    fund = fetch_funding_hyperliquid(symbol, refresh=refresh)
    return spot, perp, fund
