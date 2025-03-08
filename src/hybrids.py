"""Hybrid strategies combining the validated edges.

Each hybrid is theoretically motivated:

H1 — Vol-targeted meta-ensemble:
    Combines the meta-ensemble's directional vote with Moreira & Muir
    (2017) vol-management. Position = consensus × (target_vol /
    realized_vol), capped. Should improve risk-adjusted returns on top
    of the ensemble's already-validated alpha.

H2 — Carry + meta-ensemble risk-parity portfolio:
    Two genuinely uncorrelated edges (carry is delta-neutral, meta-
    ensemble is directional). Risk-parity weights from train-period
    vols. Diversification benefit should beat either alone.

H3 — Cross-asset confirmed meta-ensemble:
    Only go long when BTC meta-ensemble AND ETH meta-ensemble agree.
    Cross-asset replication is the gold standard for distinguishing
    real signal from single-asset noise.

H4 — Regime-conditional carry:
    Scale carry exposure by macro regime score. Carry premium tends to
    expand in bullish regimes (high leverage demand) and compress in
    bears. Position = carry_signal × (1 + 0.5 × meta_consensus).

H5 — Contrarian + trend-confirm (the 'first green flicker' refined):
    Long when (Z-score < -1.5σ AND VDB > 1) — accumulate after stress
    AND once upside vol has begun to dominate. OCM-aligned.
"""
from __future__ import annotations
import pandas as pd
import numpy as np

from .statistics import ANN
from .meta_ensemble import meta_signals, meta_ensemble


def vol_target_overlay(consensus: pd.Series, returns: pd.Series,
                        target_vol: float = 0.40,
                        vol_lookback: int = 30,
                        max_leverage: float = 1.5) -> pd.Series:
    """Apply vol-targeting on top of a signal. Position = signal *
    (target / realized_vol), clipped to max_leverage."""
    realized = returns.rolling(vol_lookback).std() * np.sqrt(ANN)
    scale = (target_vol / realized).clip(upper=max_leverage)
    return (consensus * scale).fillna(0)


def hybrid_h1_vol_targeted_meta(df: pd.DataFrame, sply_ex, hashrate,
                                  mvrv, fg, target_vol: float = 0.40
                                  ) -> pd.Series:
    """Vol-targeted meta-ensemble (H1)."""
    sigs = meta_signals(df, sply_ex, hashrate, mvrv, fg)
    consensus = meta_ensemble(sigs)["continuous"]
    btc_ret = df["Close"].pct_change()
    return vol_target_overlay(consensus, btc_ret, target_vol)


def hybrid_h2_50_50(carry_returns: pd.Series, meta_returns: pd.Series
                    ) -> pd.Series:
    """Notional-equal 50/50 carry + meta-ensemble. Each gets 50% of
    capital. Better than naive risk parity here because carry's
    extreme-low vol would otherwise dominate inverse-vol weighting,
    losing the directional upside of the meta-ensemble."""
    idx = carry_returns.index.union(meta_returns.index).sort_values()
    cr = carry_returns.reindex(idx).fillna(0)
    mr = meta_returns.reindex(idx).fillna(0)
    return 0.5 * cr + 0.5 * mr


def hybrid_h2_portfolio_returns(carry_returns: pd.Series,
                                 meta_returns: pd.Series,
                                 train_end: pd.Timestamp | None = None
                                 ) -> tuple[pd.Series, dict]:
    """Risk-parity 2-component portfolio (H2). Inverse-vol weights from
    train-period only (last 30% reserved for OOS)."""
    idx = carry_returns.index.union(meta_returns.index).sort_values()
    cr = carry_returns.reindex(idx).fillna(0)
    mr = meta_returns.reindex(idx).fillna(0)

    if train_end is None:
        # Use first 70% for weight estimation
        cut = int(len(idx) * 0.7)
        train_end = idx[cut]

    cr_train = cr[cr.index <= train_end]
    mr_train = mr[mr.index <= train_end]

    cr_vol = max(cr_train.std(), 1e-6)
    mr_vol = max(mr_train.std(), 1e-6)
    inv_total = 1 / cr_vol + 1 / mr_vol
    w_cr = (1 / cr_vol) / inv_total
    w_mr = (1 / mr_vol) / inv_total

    port = w_cr * cr + w_mr * mr
    return port, {"w_carry": w_cr, "w_meta": w_mr,
                   "carry_train_vol": cr_vol, "meta_train_vol": mr_vol,
                   "train_end": train_end}


def hybrid_h3_cross_asset(df_btc: pd.DataFrame, df_eth: pd.DataFrame,
                           cm_btc, cm_eth, fg) -> pd.Series:
    """Cross-asset confirmed signal: long BTC only when BOTH BTC and
    ETH meta-ensembles agree (consensus >= 0.5)."""
    btc_sigs = meta_signals(df_btc, cm_btc["SplyExNtv"],
                              cm_btc["HashRate"], cm_btc["CapMVRVCur"], fg)
    eth_sigs = meta_signals(df_eth, cm_eth["SplyExNtv"],
                              cm_eth["HashRate"], cm_eth["CapMVRVCur"], fg)
    btc_cons = meta_ensemble(btc_sigs)["continuous"]
    eth_cons = meta_ensemble(eth_sigs)["continuous"]

    idx = df_btc.index
    btc_cons = btc_cons.reindex(idx).fillna(0)
    eth_cons = eth_cons.reindex(idx).fillna(0)

    # Both must be at least majority
    confirmed = ((btc_cons >= 0.5) & (eth_cons >= 0.5)).astype(float)
    return confirmed


def hybrid_h4_regime_conditional_carry(carry_returns: pd.Series,
                                        meta_consensus: pd.Series
                                        ) -> pd.Series:
    """Scale carry by macro regime score. When regime is strongly long,
    carry premium tends to be high — lever up. When regime is bearish,
    de-risk."""
    idx = carry_returns.index
    mc = meta_consensus.reindex(idx, method="ffill").fillna(0.5)
    # Multiplier ranges 0.5x (bearish) to 1.5x (max bullish)
    multiplier = 0.5 + 1.0 * mc
    return carry_returns * multiplier


def hybrid_h5_contrarian_trend(df: pd.DataFrame, mvrv: pd.Series
                                ) -> pd.Series:
    """OCM's "first green flicker" — buy when stress + early reversal:
    long when MVRV percentile is in bottom 30% AND VDB > 1.

    Conditions are individually weak, but joint condition is rare and
    historically the strongest alpha environment in OCM's framework.
    """
    from .onchain_signals import mvrv_percentile_signal
    from .ocm_signals import vdb_signal
    cheap = mvrv_percentile_signal(mvrv, 0.30, 0.50).reindex(df.index).fillna(0)
    upside_dominating = vdb_signal(df["Close"], 30).reindex(df.index).fillna(0)
    return ((cheap > 0) & (upside_dominating > 0)).astype(float)
