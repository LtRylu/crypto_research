"""Multi-cut robustness: run a strategy at multiple train/test boundaries
and report the distribution of Sharpe ratios.

A single 70/30 split gives one Sharpe estimate. The "true" generalization
ability of a strategy is reflected in how stable that Sharpe is across
different points where you draw the train/test line. If your candidate
has Sharpe 1.0 at one cut but -0.2 at another, you don't have a
strategy — you have a coincidence.

This is a poor-man's CPCV. Full Combinatorial Purged Cross-Validation
(López de Prado 2018) with embargo would be more rigorous, but for
single-asset strategies the multi-cut sweep captures the same intuition
with much less plumbing.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

from .statistics import sharpe, summarize


def multi_cut_eval(strategy_fn, df_or_closes, holdout_fracs: list[float],
                    is_multi_asset: bool = False, **strategy_kwargs) -> pd.DataFrame:
    """Evaluate a fixed strategy at multiple train/test cut points.

    For each fraction f in holdout_fracs, the last f of history is the
    holdout. The strategy (with its FIXED params) is computed on the
    full series so rolling indicators warm up properly, but only the
    holdout slice is scored. Returns a DataFrame: one row per cut.
    """
    rows = []
    for f in holdout_fracs:
        n = len(df_or_closes)
        cut = int(n * (1 - f))
        if is_multi_asset:
            # df_or_closes is a wide closes frame; backtester handles position
            # generation directly via strategy_fn(closes, **kwargs)
            from .multi_asset import backtest_multi
            pos = strategy_fn(df_or_closes, **strategy_kwargs)
            holdout_closes = df_or_closes.iloc[cut:]
            holdout_pos = pos.reindex(holdout_closes.index)
            bt = backtest_multi(holdout_closes, holdout_pos)
            rets = bt["returns"]
        else:
            from .backtester import backtest
            sig = strategy_fn(df_or_closes, **strategy_kwargs)
            holdout = df_or_closes.iloc[cut:]
            holdout_sig = sig.reindex(holdout.index)
            bt = backtest(holdout, holdout_sig)
            rets = bt["returns"]
        s = summarize(rets)
        rows.append({
            "holdout_frac": f,
            "n_holdout_days": len(rets),
            "sharpe": s["sharpe"],
            "sortino": s["sortino"],
            "cagr": s["cagr"],
            "max_dd": s["max_dd"],
            "vol_ann": s["vol_ann"],
        })
    return pd.DataFrame(rows)
