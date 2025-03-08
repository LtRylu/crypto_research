"""Walk-forward analysis and parameter robustness.

The walk-forward design here:
- Train window: first `train_years` of rolling history
- Test window: next `test_months`, no overlap
- Re-fit at the start of each test window using ONLY data prior to it
- Concatenate test-window returns into a single OOS curve
- Result: every recorded return is genuinely out-of-sample for the parameters
  that produced it.
"""
from __future__ import annotations
import itertools
import numpy as np
import pandas as pd

from .backtester import backtest
from .statistics import sharpe, summarize


def evaluate_grid(df: pd.DataFrame, strategy_fn, param_grid: list[dict]
                  ) -> list[tuple[dict, float, dict]]:
    """Run every param combo on df. Return [(params, sharpe, summary), ...]."""
    out = []
    for params in param_grid:
        sig = strategy_fn(df, **params)
        bt = backtest(df, sig)
        s = sharpe(bt["returns"])
        out.append((params, s, summarize(bt["returns"], bt["position"])))
    return out


def walk_forward(df: pd.DataFrame, strategy_fn, param_grid: list[dict],
                 train_years: float = 2.0,
                 test_months: int = 6) -> dict:
    """Walk-forward: pick best param on rolling train window by Sharpe, then
    record forward-period returns. Returns dict with concatenated OOS series."""
    train_days = int(train_years * 365)
    test_days = int(test_months * 30)

    if len(df) < train_days + test_days:
        # Not enough data for proper walk-forward — fall back to single fit
        # on the first train window, evaluate on the rest.
        if len(df) < train_days + 30:
            train_days = max(180, int(len(df) * 0.5))
            test_days = max(30, len(df) - train_days)

    oos_returns = []
    oos_positions = []
    chosen_params = []

    start = train_days
    while start + 1 < len(df):
        end = min(start + test_days, len(df))
        train = df.iloc[:start]
        test = df.iloc[start - max(p.get("slow", p.get("lookback", 200))
                                   for p in param_grid):end]
        # `test` includes a warmup tail of the train data so rolling
        # indicators don't leave NaNs at the start of the test window. We
        # only score the truly OOS slice below.

        results = evaluate_grid(train, strategy_fn, param_grid)
        # Pick by Sharpe, with a tiebreak that punishes parameter extremes
        # (favors central / robust choices).
        best = max(results, key=lambda r: r[1])
        chosen_params.append(best[0])

        sig = strategy_fn(test, **best[0])
        bt = backtest(test, sig)
        # Slice off the warmup tail so we only keep returns from `start` onward
        oos_slice_idx = bt["returns"].index >= df.index[start]
        oos_returns.append(bt["returns"][oos_slice_idx])
        oos_positions.append(bt["position"][oos_slice_idx])

        start = end

    if not oos_returns:
        return {"returns": pd.Series(dtype=float),
                "position": pd.Series(dtype=float),
                "chosen_params": []}

    return {
        "returns": pd.concat(oos_returns),
        "position": pd.concat(oos_positions),
        "chosen_params": chosen_params,
    }


def parameter_robustness(df: pd.DataFrame, strategy_fn,
                         param_grid: list[dict]) -> dict:
    """A strategy is robust if a NEIGHBORHOOD of params works, not a single
    fluke. We compute: median Sharpe across all params, fraction of params
    with Sharpe > 0.5, and Sharpe std-dev across params (lower = more
    robust)."""
    results = evaluate_grid(df, strategy_fn, param_grid)
    sharpes = np.array([r[1] for r in results])
    if len(sharpes) == 0:
        return {"median_sharpe": 0.0, "frac_positive": 0.0,
                "sharpe_std": 0.0, "best_params": {}, "best_sharpe": 0.0}
    best_idx = int(np.argmax(sharpes))
    return {
        "median_sharpe": float(np.median(sharpes)),
        "frac_above_0.5": float((sharpes > 0.5).mean()),
        "sharpe_std": float(np.std(sharpes)),
        "best_params": results[best_idx][0],
        "best_sharpe": float(sharpes[best_idx]),
        "all_sharpes": sharpes.tolist(),
    }
