"""Bootstrap and permutation tests for honest uncertainty quantification.

A point estimate of Sharpe is meaningless without a confidence interval.
A "passing" gate is meaningless without a false-positive rate. This file
provides both.

References:
- Politis & Romano (1994), "The Stationary Bootstrap"
- López de Prado (2018), "Advances in Financial Machine Learning" Ch. 11
"""
from __future__ import annotations
import numpy as np
import pandas as pd

from .statistics import sharpe, ANN


def block_bootstrap_sharpe(returns: pd.Series, block_size: int = 50,
                            n_reps: int = 1000, seed: int = 42
                            ) -> tuple[float, float, float, np.ndarray]:
    """Stationary block bootstrap for Sharpe ratio CI.

    Block size matters: too small destroys serial dependence, too large
    leaves few independent draws. 50 days at daily frequency captures
    most short-term autocorrelation in crypto without being unwieldy.

    Returns (mean, lower_5pct, upper_95pct, full_distribution).
    """
    r = returns.dropna().values
    if len(r) < block_size * 2:
        return (sharpe(returns), np.nan, np.nan, np.array([]))

    rng = np.random.default_rng(seed)
    n = len(r)
    n_blocks = int(np.ceil(n / block_size))
    sharpes = np.empty(n_reps)
    for i in range(n_reps):
        # Sample block start indices uniformly
        starts = rng.integers(0, n - block_size + 1, size=n_blocks)
        sample = np.concatenate([r[s:s + block_size] for s in starts])[:n]
        sd = sample.std()
        sharpes[i] = (np.sqrt(ANN) * sample.mean() / sd) if sd > 0 else 0.0
    return (
        float(sharpes.mean()),
        float(np.quantile(sharpes, 0.025)),
        float(np.quantile(sharpes, 0.975)),
        sharpes,
    )


def permutation_test_sharpe(returns: pd.Series, n_reps: int = 1000,
                             seed: int = 42) -> tuple[float, float]:
    """How often does shuffling returns produce a Sharpe at least as good
    as the observed one?

    A naive permutation breaks autocorrelation, which inflates the test's
    rejection rate. We use a *block* permutation to preserve short-term
    serial structure. Specifically: we shuffle the *signs* of 50-day
    blocks. Under H0 (no edge), the strategy is just random direction
    on the same volatility profile.

    Returns (p_value, observed_sharpe).
    """
    r = returns.dropna().values
    observed = sharpe(returns)
    if len(r) < 100:
        return (1.0, observed)

    rng = np.random.default_rng(seed)
    block_size = 50
    n = len(r)
    n_blocks = int(np.ceil(n / block_size))
    null_sharpes = np.empty(n_reps)
    for i in range(n_reps):
        signs = rng.choice([-1, 1], size=n_blocks)
        flipped = r.copy()
        for b in range(n_blocks):
            s = b * block_size
            e = min((b + 1) * block_size, n)
            flipped[s:e] *= signs[b]
        sd = flipped.std()
        null_sharpes[i] = (np.sqrt(ANN) * flipped.mean() / sd) if sd > 0 else 0.0
    p = float((null_sharpes >= observed).mean())
    return (p, observed)
