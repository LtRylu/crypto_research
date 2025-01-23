# Crypto Research: Robust Strategy Discovery for BTC & ETH

A research project that hunts for **genuinely profitable, non-overfit** trading
strategies on Bitcoin and Ethereum. Methodology is the point. Returns are easy
to fabricate; statistical honesty is hard.

## Anti-overfitting principles

This project deliberately stacks the deck *against* itself:

1. **Frozen out-of-sample (OOS) holdout.** The final ~30% of history is never
   used for parameter selection or strategy choice. It is touched exactly once,
   at the end.
2. **Walk-forward analysis.** Parameters are re-fit on rolling windows; only
   *next-window* returns are recorded. No single-point fits.
3. **Deflated Sharpe Ratio (DSR).** Every reported Sharpe is deflated by the
   number of trials run, following Bailey & López de Prado (2014). A nominal
   Sharpe of 1.5 across 50 trials is *not* a discovery.
4. **Realistic frictions.** 10 bps per side (20 bps round-trip) + 5 bps
   slippage on every trade.
5. **Parameter robustness.** A strategy is only accepted if a *neighborhood*
   of parameters works — not a single sweet spot.
6. **Minimum-trades guard.** Strategies with < 30 trades on the test window
   are rejected for lack of statistical power.
7. **Concentration check.** If > 40% of profit comes from < 5% of trades, the
   strategy is flagged as fragile.
8. **Buy-and-hold benchmark.** Risk-adjusted outperformance vs. buy-and-hold,
   not absolute return, is the bar.

## Layout

```
crypto_research/
├── src/
│   ├── data_loader.py     # Fetch + cache BTC/ETH OHLCV
│   ├── strategies.py      # Signal generators
│   ├── backtester.py      # Vectorized backtester with costs
│   ├── statistics.py      # Sharpe, DSR, PSR, drawdown, etc.
│   └── walk_forward.py    # Walk-forward + robustness
├── run_research.py        # Main entry point
├── results/               # Generated equity curves & report
└── data/                  # Cached price data
```

## Running

```
pip install -r requirements.txt
python run_research.py
```

Outputs `results/REPORT.md` with all findings and equity-curve plots.
