"""Performance statistics with proper multiple-testing adjustments.

Key references:
- Bailey & López de Prado, "The Deflated Sharpe Ratio" (2014)
- Bailey & López de Prado, "The Sharpe Ratio Efficient Frontier" (2012)
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy import stats

ANN = 365  # crypto trades 7 days/week


def sharpe(returns: pd.Series, periods: int = ANN) -> float:
    r = returns.dropna()
    sd = r.std()
    if sd == 0 or len(r) < 2:
        return 0.0
    return float(np.sqrt(periods) * r.mean() / sd)


def sortino(returns: pd.Series, periods: int = ANN) -> float:
    r = returns.dropna()
    downside = r[r < 0].std()
    if downside == 0 or len(r) < 2:
        return 0.0
    return float(np.sqrt(periods) * r.mean() / downside)


def max_drawdown(equity: pd.Series) -> float:
    peak = equity.cummax()
    dd = (equity - peak) / peak
    return float(dd.min())


def cagr(equity: pd.Series, periods: int = ANN) -> float:
    if len(equity) < 2 or equity.iloc[0] <= 0:
        return 0.0
    years = len(equity) / periods
    return float((equity.iloc[-1] / equity.iloc[0]) ** (1 / years) - 1)


def probabilistic_sharpe_ratio(returns: pd.Series, sr_benchmark: float = 0.0,
                               periods: int = ANN) -> float:
    """Probability that the *true* Sharpe exceeds the benchmark, given the
    sample. Accounts for skew and kurtosis of returns."""
    r = returns.dropna()
    n = len(r)
    if n < 30:
        return 0.0
    sr_hat = sharpe(r, periods) / np.sqrt(periods)  # per-period
    skew = stats.skew(r)
    kurt = stats.kurtosis(r, fisher=True)
    sr_bench = sr_benchmark / np.sqrt(periods)
    denom = np.sqrt((1 - skew * sr_hat + ((kurt) / 4) * sr_hat ** 2) / (n - 1))
    if denom == 0:
        return 0.0
    z = (sr_hat - sr_bench) / denom
    return float(stats.norm.cdf(z))


def deflated_sharpe_ratio(returns: pd.Series, n_trials: int,
                          variance_of_trial_srs: float,
                          periods: int = ANN) -> float:
    """Probability that the observed Sharpe is real, after deflating for
    n_trials independent strategy variants tried.

    Bailey & López de Prado (2014). variance_of_trial_srs is the variance of
    annualized Sharpes across the trials searched.
    """
    if n_trials < 1:
        n_trials = 1
    emc = 0.5772156649  # Euler-Mascheroni
    # Expected max Sharpe under the null when n trials are searched
    z_alpha = stats.norm.ppf(1 - 1 / n_trials) if n_trials > 1 else 0
    z_beta = stats.norm.ppf(1 - 1 / (n_trials * np.e)) if n_trials > 1 else 0
    expected_max = np.sqrt(variance_of_trial_srs) * (
        (1 - emc) * z_alpha + emc * z_beta
    )
    return probabilistic_sharpe_ratio(returns, sr_benchmark=expected_max,
                                      periods=periods)


def trade_stats(returns: pd.Series, position: pd.Series) -> dict:
    """Group consecutive nonzero positions into trades and summarize."""
    pos = position.fillna(0).values
    rets = returns.fillna(0).values
    trades = []
    i = 0
    while i < len(pos):
        if pos[i] == 0:
            i += 1
            continue
        j = i
        sign = np.sign(pos[i])
        while j < len(pos) and np.sign(pos[j]) == sign and pos[j] != 0:
            j += 1
        trade_ret = float(np.prod(1 + rets[i:j]) - 1)
        trades.append(trade_ret)
        i = j
    if not trades:
        return {"n_trades": 0, "win_rate": 0.0, "avg_trade": 0.0,
                "top5_pct_share": 0.0}
    trades = np.array(trades)
    abs_sum = np.abs(trades).sum()
    sorted_abs = np.sort(np.abs(trades))[::-1]
    top5 = sorted_abs[: max(1, int(len(trades) * 0.05))].sum()
    return {
        "n_trades": int(len(trades)),
        "win_rate": float((trades > 0).mean()),
        "avg_trade": float(trades.mean()),
        "top5_pct_share": float(top5 / abs_sum) if abs_sum > 0 else 0.0,
    }


def return_concentration(returns: pd.Series, top_frac: float = 0.05) -> float:
    """Share of |total return| driven by the top `top_frac` largest-magnitude
    days. Universal across discrete and continuous strategies. If a tiny
    handful of days drives the bulk of PnL, the strategy is fragile."""
    r = returns.dropna().values
    if len(r) == 0:
        return 0.0
    abs_r = np.abs(r)
    total = abs_r.sum()
    if total == 0:
        return 0.0
    k = max(1, int(len(r) * top_frac))
    top = np.sort(abs_r)[::-1][:k].sum()
    return float(top / total)


def summarize(returns: pd.Series, position: pd.Series | None = None) -> dict:
    eq = (1 + returns.fillna(0)).cumprod()
    out = {
        "sharpe": sharpe(returns),
        "sortino": sortino(returns),
        "cagr": cagr(eq),
        "max_dd": max_drawdown(eq),
        "vol_ann": float(returns.std() * np.sqrt(ANN)),
        "psr": probabilistic_sharpe_ratio(returns, sr_benchmark=0.0),
        "return_top5_share": return_concentration(returns, 0.05),
        "n_obs": int(returns.dropna().shape[0]),
    }
    if position is not None:
        out.update(trade_stats(returns, position))
    return out
