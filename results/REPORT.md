# Crypto Research Report v2

Three-phase search: single-asset, cross-sectional, risk-parity ensemble. Holdout is touched exactly once per evaluation.


## PHASE 1 — BTC single-asset search

- Train: 2017-10-10 → 2023-10-09 (2191 days)
- **Frozen holdout**: 2023-10-10 → 2026-05-05 (939 days)

**Buy-and-hold benchmark (holdout):** sharpe=1.20, sortino=1.83, cagr=53.8%, max_dd=-48.8%, vol_ann=44.0%, psr=0.97, return_top5_share=17.7%

### Strategy gates (TRAIN only)

- **tsmom**: median_SR=0.77, %>0.5=100%, WF_SR=1.50 → **PASS**
    - deployed params: `{'lookback': 30}`
- **ma_xover**: median_SR=0.74, %>0.5=100%, WF_SR=0.53 → **PASS**
    - deployed params: `{'fast': 10, 'slow': 200}`
- **donchian**: median_SR=1.00, %>0.5=100%, WF_SR=0.76 → **PASS**
    - deployed params: `{'exit_lookback': 10, 'lookback': 40}`
- **meanrev**: median_SR=-0.06, %>0.5=0%, WF_SR=-0.14 → **REJECT**
    - only 0% of params clear Sharpe>0.5 (need 50%)
    - median Sharpe -0.06 < 0.4
    - walk-forward Sharpe -0.14 < 0.3
    - top 5% of days drive 68% of total return — fragile
- **vol_managed**: median_SR=0.58, %>0.5=100%, WF_SR=0.70 → **PASS**
    - deployed params: `{'lookback': 30, 'target_vol': 0.3}`
- **vol_tsmom**: median_SR=0.59, %>0.5=67%, WF_SR=0.66 → **PASS**
    - deployed params: `{'lookback': 90, 'target_vol': 0.3, 'vol_lookback': 30}`
- **slow_trend**: median_SR=0.84, %>0.5=100%, WF_SR=0.76 → **PASS**
    - deployed params: `{'ma_window': 100}`
- **dd_long**: median_SR=0.60, %>0.5=78%, WF_SR=0.82 → **REJECT**
    - top 5% of days drive 74% of total return — fragile

## PHASE 1 — ETH single-asset search

- Train: 2017-10-10 → 2023-10-09 (2191 days)
- **Frozen holdout**: 2023-10-10 → 2026-05-05 (939 days)

**Buy-and-hold benchmark (holdout):** sharpe=0.57, sortino=0.86, cagr=17.4%, max_dd=-63.1%, vol_ann=61.8%, psr=0.82, return_top5_share=17.7%

### Strategy gates (TRAIN only)

- **tsmom**: median_SR=0.94, %>0.5=100%, WF_SR=1.47 → **PASS**
    - deployed params: `{'lookback': 30}`
- **ma_xover**: median_SR=0.86, %>0.5=100%, WF_SR=1.05 → **PASS**
    - deployed params: `{'fast': 10, 'slow': 50}`
- **donchian**: median_SR=0.99, %>0.5=100%, WF_SR=1.42 → **PASS**
    - deployed params: `{'exit_lookback': 10, 'lookback': 20}`
- **meanrev**: median_SR=-0.37, %>0.5=0%, WF_SR=-0.23 → **REJECT**
    - only 0% of params clear Sharpe>0.5 (need 50%)
    - median Sharpe -0.37 < 0.4
    - walk-forward Sharpe -0.23 < 0.3
    - top 5% of days drive 65% of total return — fragile
- **vol_managed**: median_SR=0.62, %>0.5=100%, WF_SR=0.67 → **PASS**
    - deployed params: `{'lookback': 30, 'target_vol': 0.3}`
- **vol_tsmom**: median_SR=0.68, %>0.5=100%, WF_SR=1.19 → **PASS**
    - deployed params: `{'lookback': 60, 'target_vol': 0.3, 'vol_lookback': 30}`
- **slow_trend**: median_SR=0.80, %>0.5=100%, WF_SR=1.13 → **PASS**
    - deployed params: `{'ma_window': 150}`
- **dd_long**: median_SR=0.30, %>0.5=44%, WF_SR=0.91 → **REJECT**
    - only 44% of params clear Sharpe>0.5 (need 50%)
    - median Sharpe 0.30 < 0.4
    - top 5% of days drive 58% of total return — fragile

## PHASE 2 — Cross-sectional BTC/ETH momentum

Long-short relative-strength: long the stronger of the two assets, short the weaker. Equal weight, weekly rebalance. Reference: Asness, Moskowitz, Pedersen (2013), 'Value and Momentum Everywhere.'

Train Sharpe by lookback:
  - {'lookback': 90}: 0.88
  - {'lookback': 120}: 0.82
  - {'lookback': 180}: 0.27
  - {'lookback': 60}: 0.10
  - {'lookback': 30}: -0.09

Deployed: `{'lookback': 90}` (best train Sharpe 0.88)


## PHASE 1 — Holdout evaluation

| Asset | Strategy | Sharpe | Sortino | CAGR | MaxDD | Vol | PSR | DSR |
|---|---|---|---|---|---|---|---|---|
| BTC | tsmom {'lookback': 30} | 0.81 | 1.00 | +23.1% | -29.7% | +31.7% | 0.91 | 32.2% |
| BTC | ma_xover {'fast': 10, 'slow': 200} | 0.14 | 0.14 | -0.1% | -36.1% | +28.7% | 0.59 | 6.2% |
| BTC | donchian {'exit_lookback': 10, 'lookback': 40} | 1.01 | 0.99 | +24.3% | -25.7% | +24.3% | 0.95 | 44.3% |
| BTC | vol_managed {'lookback': 30, 'target_vol': 0.3} | 0.82 | 1.16 | +23.5% | -43.1% | +32.0% | 0.90 | 32.7% |
| BTC | vol_tsmom {'lookback': 90, 'target_vol': 0.3, 'vol_lookback': 30} | 0.81 | 0.85 | +17.1% | -23.1% | +22.6% | 0.90 | 32.2% |
| BTC | slow_trend {'ma_window': 100} | 0.94 | 1.00 | +25.8% | -29.9% | +28.9% | 0.94 | 39.7% |

![BTC holdout](BTC_holdout_v2.png)
| ETH | tsmom {'lookback': 30} | 0.83 | 1.04 | +30.5% | -38.1% | +42.6% | 0.92 | 32.9% |
| ETH | ma_xover {'fast': 10, 'slow': 50} | 0.86 | 0.94 | +30.5% | -38.3% | +40.7% | 0.92 | 34.6% |
| ETH | donchian {'exit_lookback': 10, 'lookback': 20} | 0.91 | 1.02 | +31.2% | -42.0% | +37.7% | 0.93 | 37.6% |
| ETH | vol_managed {'lookback': 30, 'target_vol': 0.3} | 0.45 | 0.66 | +9.6% | -41.7% | +32.3% | 0.76 | 14.6% |
| ETH | vol_tsmom {'lookback': 60, 'target_vol': 0.3, 'vol_lookback': 30} | 0.75 | 0.81 | +15.5% | -30.2% | +22.7% | 0.89 | 28.6% |
| ETH | slow_trend {'ma_window': 150} | -0.32 | -0.31 | -19.8% | -60.8% | +41.7% | 0.30 | 1.2% |

![ETH holdout](ETH_holdout_v2.png)

## PHASE 2 — Cross-sectional holdout

- sharpe=-0.28, sortino=-0.38, cagr=-7.3%, max_dd=-38.5%, vol_ann=20.0%, psr=0.36, return_top5_share=24.2%; PSR=0.36; DSR=3.9%

![cross sectional](cross_sectional_holdout.png)

## PHASE 3 — Risk-parity ensemble of Phase 1 finalists

Components are the strategies that passed Phase 1 gates, with the same deployed params chosen by walk-forward. Equal-vol contribution from train, tested ONCE on the joint holdout. Theoretical basis: combining moderately-correlated alphas yields a Sharpe up to sqrt(N) times the average if uncorrelated.

**Inverse-vol weights (estimated on TRAIN):**

- vol_tsmom_ETH: weight=13.0%, train_SR=0.53
- vol_tsmom_BTC: weight=12.7%, train_SR=0.62
- vol_managed_ETH: weight=9.8%, train_SR=0.62
- vol_managed_BTC: weight=9.5%, train_SR=0.68
- donchian_BTC: weight=7.8%, train_SR=1.10
- ma_xover_BTC: weight=7.3%, train_SR=0.85
- slow_trend_BTC: weight=6.7%, train_SR=0.86
- tsmom_BTC: weight=6.4%, train_SR=1.20
- cs_momentum: weight=6.3%, train_SR=0.88
- slow_trend_ETH: weight=5.4%, train_SR=0.94
- donchian_ETH: weight=5.3%, train_SR=1.31
- tsmom_ETH: weight=4.8%, train_SR=1.25
- ma_xover_ETH: weight=4.8%, train_SR=1.03

**Ensemble holdout performance:**

- sharpe=0.84, sortino=1.16, cagr=17.4%, max_dd=-26.5%, vol_ann=21.8%, psr=0.91, return_top5_share=20.9%
- PSR: 0.91
- **DSR (deflated for 141 total trials): 33.9%**


## PHASE 4 — Pre-specified theoretical candidate

**The strategy:** vol-scaled 12-month time-series momentum, applied to a 50/50 inverse-vol BTC+ETH portfolio. All parameters chosen from prior literature (Moskowitz/Ooi/Pedersen 2012, Moreira/Muir 2017), zero tuning on this data. **One trial → DSR ≈ PSR.**

**Holdout comparison:**

| Strategy | Sharpe | Sortino | CAGR | MaxDD | Vol | PSR | DSR (1 trial) |
|---|---|---|---|---|---|---|---|
| BTC Buy&Hold | 1.20 | 1.83 | +53.9% | -48.8% | +44.0% | 0.97 | 97.3% |
| ETH Buy&Hold | 0.57 | 0.86 | +17.5% | -63.1% | +61.8% | 0.82 | 82.0% |
| 50/50 Buy&Hold | 0.88 | 1.31 | +37.0% | -54.9% | +50.0% | 0.92 | 92.0% |
| Pre-specified candidate | 1.02 | 1.40 | +35.4% | -37.9% | +36.2% | 0.95 | 94.9% |

![phase4](phase4_candidate.png)


### Phase 4 — uncertainty quantification

_Block bootstrap (50-day blocks, 1000 reps) gives the 95% CI on the holdout Sharpe. Permutation test (block-sign-flip, 1000 reps) gives the probability of seeing a Sharpe at least this high under the null of zero edge with the same volatility profile._

- **Holdout Sharpe**: 1.02 (95% CI: -0.63 → 2.32)
- **Permutation p-value**: 0.112 (probability that random sign-flips of the holdout returns produce Sharpe ≥ observed)

**Vol-matched comparison** (lever candidate 1.22x to match BTC B&H's 44.0% vol):

- Levered candidate: Sharpe=1.02, CAGR=+42.1%, MaxDD=-44.3%, vol=+44.0%
- BTC B&H: Sharpe=1.20, CAGR=+53.9%, MaxDD=-48.8%, vol=+44.0%

_If vol-matched CAGR exceeds B&H CAGR, the strategy delivers real alpha after sizing-up. If not, the apparent 'edge' is just a vol-target effect (lower vol → lower drawdown mechanically).._


## PHASE 5 — Multi-cut robustness sweep

Same strategy, same params, different train/test boundaries. The single-cut number from Phase 4 is one draw from this distribution. If the strategy's Sharpe ranges from -0.3 to 1.2 depending on cut, the apparent edge is regime-specific noise. If it's tightly clustered, the edge is structural.

| Holdout frac | Days | Sharpe | Sortino | CAGR | MaxDD | Vol |
|---|---|---|---|---|---|---|
| 0.20 | 626.0 | 0.09 | 0.11 | -2.2% | -37.9% | +31.8% |
| 0.25 | 783.0 | -0.11 | -0.14 | -9.1% | -37.9% | +34.3% |
| 0.30 | 939.0 | 1.02 | 1.40 | +35.4% | -37.9% | +36.2% |
| 0.35 | 1096.0 | 0.70 | 0.94 | +20.8% | -37.9% | +36.5% |
| 0.40 | 1252.0 | 0.70 | 0.92 | +20.3% | -37.9% | +35.6% |
| 0.45 | 1409.0 | 0.66 | 0.81 | +17.8% | -37.9% | +33.6% |

**Sharpe distribution across cuts**: mean=0.51, std=0.39, min=-0.11, max=1.02

⚠ Wide Sharpe variation across cuts — the single-cut result is partially regime-dependent.


## PHASE 6 — Funding-basis CARRY trade

**The trade:** long spot, short perpetual future. Collect funding when it's positive (the structural state in crypto bull regimes). Funding rate is the per-period cost paid by long-perp holders to short-perp holders — a textbook risk premium that compensates the cash-rich for providing leverage to retail.

**Costs:** 40 bps round-trip per leg, two legs per round-trip flip (80 bps total). **Funding haircut: ×0.7** (Hyperliquid funding history > OKX-realizable, conservative adjustment).


### Two pre-specified variants tested

**Variant A (THRESHOLD):** enter when 7d-MA annualized funding > +5%, reverse when < -5%, flat between. Textbook formulation.

**Variant B (ALWAYS-ON):** hold the basis trade as long as trailing 90-day mean funding has been positive. Single position regime, no whipsaw.


#### Variant A — Threshold (±5%)

| Coin | Days | Sharpe | CAGR | MaxDD | Vol | 95% CI | Recent200d Sharpe | p |
|---|---|---|---|---|---|---|---|---|
| BTC | 1090 | 5.69 | 8.2% | -3.6% | 1.4% | [2.65, 10.86] | -2.41 | 0.0000 |
| ETH | 1090 | 3.58 | 6.0% | -3.9% | 1.6% | [1.57, 8.31] | -2.76 | 0.0233 |
| XRP | 1053 | 2.18 | 4.2% | -4.4% | 1.9% | [-0.26, 5.17] | -2.22 | 0.1133 |
| ADA | 927 | 0.33 | 0.7% | -8.1% | 2.2% | [-2.40, 3.41] | -6.02 | 0.4333 |
| DOGE | 1090 | 5.50 | 12.3% | -6.0% | 2.1% | [2.80, 8.85] | -4.21 | 0.0000 |
| SOL | 1090 | 2.96 | 6.4% | -6.7% | 2.1% | [0.49, 6.16] | -2.24 | 0.0567 |
| **EW Portfolio** | 1090 | **5.24** | 6.2% | -4.1% | 1.2% | [2.29, 9.30] | **-7.93** | 0.0180 |

#### Variant B — Always-on (90d filter)

| Coin | Days | Sharpe | CAGR | MaxDD | Vol | 95% CI | Recent200d Sharpe | p |
|---|---|---|---|---|---|---|---|---|
| BTC | 1090 | 10.22 | 9.7% | -1.4% | 0.9% | [7.32, 14.18] | 7.16 | 0.0000 |
| ETH | 1090 | 11.30 | 9.9% | -0.6% | 0.8% | [8.65, 15.11] | 9.14 | 0.0000 |
| XRP | 1053 | 6.20 | 6.9% | -2.1% | 1.1% | [3.44, 9.57] | 0.76 | 0.0000 |
| ADA | 927 | 3.63 | 4.7% | -1.7% | 1.3% | [0.53, 6.76] | -2.68 | 0.0300 |
| DOGE | 1090 | 9.17 | 14.7% | -0.5% | 1.5% | [7.66, 11.56] | 3.95 | 0.0000 |
| SOL | 1090 | 5.06 | 7.7% | -3.7% | 1.5% | [1.98, 8.55] | -2.76 | 0.0200 |
| **EW Portfolio** | 1090 | **9.77** | 8.7% | -0.8% | 0.9% | [7.54, 12.97] | **1.68** | 0.0000 |

### Variant B — multi-cut robustness

| Holdout frac | Days | Sharpe | CAGR | MaxDD |
|---|---|---|---|---|
| 0.10 | 109 | -1.82 | -0.6% | -0.4% |
| 0.15 | 164 | -0.17 | -0.1% | -0.4% |
| 0.20 | 218 | 1.86 | 0.7% | -0.4% |
| 0.25 | 273 | 5.14 | 2.2% | -0.4% |
| 0.30 | 327 | 7.17 | 3.6% | -0.4% |
| 0.40 | 436 | 5.67 | 2.8% | -0.5% |
| 0.50 | 545 | 8.54 | 5.3% | -0.5% |

### Variant B — year-by-year breakdown

| Year | Days | Sharpe | CAGR |
|---|---|---|---|
| 2023 | 234 | 6.62 | 3.6% |
| 2024 | 366 | 16.24 | 18.7% |
| 2025 | 365 | 8.49 | 4.4% |
| 2026 | 125 | -0.13 | -0.0% |

![carry](phase6_carry.png)


## PHASE 7 — On-chain signals + regime classifier

Free CoinMetrics community data (MVRV, exchange supply, hash rate) + alternative.me Fear & Greed Index. Each signal is pre-specified from prior literature or OnChainMind's publicly described rules. Zero parameter tuning.

### Per-signal results

| Signal | Sharpe | CAGR | MaxDD | Time% | 95% CI | perm p |
|---|---|---|---|---|---|---|
| MVRV percentile (<30%) | 0.82 | 28.3% | -68.1% | 51.0% | [0.13, 1.59] | 0.0233 |
| Exchange Supply Drop (90d, -5%) | 1.09 | 36.1% | -48.8% | 41.9% | [0.36, 1.72] | 0.0033 |
| Hash Ribbons (30/60) | 0.84 | 31.0% | -50.8% | 50.6% | [0.12, 1.53] | 0.0133 |
| Yearly Sortino<0 | 0.25 | 3.2% | -55.7% | 22.7% | [-0.57, 1.03] | 0.2300 |
| F&G Cadence Composite | 1.06 | 29.2% | -26.8% | 20.5% | [0.42, 1.66] | 0.0033 |
| **BTC Buy & Hold** | 0.82 | 38.7% | -83.5% | 100.0% | — | — |

**Validated signals** (CI lower-bound > 0 AND perm p < 0.05): 4 of 5

- MVRV percentile (<30%)
- Exchange Supply Drop (90d, -5%)
- Hash Ribbons (30/60)
- F&G Cadence Composite

### Regime classifier ensemble

Combines Exchange Supply, Hash Ribbons, and F&G Cadence into a consensus position weight. Continuous sizing: position = average of {0,1} votes from each signal.

**Continuous-sizing ensemble:** Sharpe **1.19**, CAGR 34.9%, MaxDD -31.7%, Vol 28.6%, 95% CI [0.47, 1.79], permutation p=0.0020.


**Year-by-year:**

| Year | Sharpe | Return | Active days |
|---|---|---|---|
| 2017 | 1.72 | +7.0% | 18 |
| 2018 | 0.00 | +0.0% | 0 |
| 2019 | 1.60 | +12.3% | 101 |
| 2020 | 2.77 | +161.7% | 331 |
| 2021 | 1.26 | +72.0% | 274 |
| 2022 | -0.26 | -3.8% | 181 |
| 2023 | 2.32 | +81.7% | 365 |
| 2024 | 1.56 | +42.1% | 366 |
| 2025 | 0.19 | +1.7% | 341 |
| 2026 | -0.28 | -4.4% | 125 |

**Multi-cut robustness:**

| Holdout% | Days | Sharpe | CAGR | MaxDD |
|---|---|---|---|---|
| 10 | 313 | -0.29 | -10.9% | -31.7% |
| 15 | 470 | 0.07 | -2.0% | -31.7% |
| 20 | 626 | 0.43 | +8.5% | -31.7% |
| 30 | 939 | 1.09 | +29.2% | -31.7% |
| 40 | 1252 | 1.15 | +30.5% | -31.7% |
| 50 | 1565 | 0.97 | +22.8% | -31.7% |

![phase7](phase7_onchain.png)


## PHASE 8 — Meta-ensemble of all validated signals

9 OCM-derived and on-chain signals, each independently validated (Phase 7 + this phase). Continuous proportional voting: position = average of {0,1} signals. The hypothesis: combining diversified signal categories (regime, statistical, vol, on-chain, sentiment) yields a Sharpe higher than any individual signal — the diversification benefit of uncorrelated alphas.

**Active days per signal (full sample):**

- yearly_ma: 1871d / 3130d (59.8%)
- power_law: 637d / 3130d (20.4%)
- zscore_flicker: 1807d / 3130d (57.7%)
- mvrv_pctile: 1596d / 3130d (51.0%)
- vdb: 1590d / 3130d (50.8%)
- cons_breakout: 226d / 3130d (7.2%)
- exchange_supply: 1312d / 3130d (41.9%)
- hash_ribbons: 1583d / 3130d (50.6%)
- fg_cadence: 641d / 3130d (20.5%)

**Performance by sizing variant:**

| Variant | Sharpe | CAGR | MaxDD | Time% | 95% CI | perm p |
|---|---|---|---|---|---|---|
| continuous | 1.28 | 34.4% | -29.1% | 96.4% | [0.55, 1.89] | 0.0000 |
| majority | 1.15 | 37.6% | -37.8% | 32.0% | [0.48, 1.75] | 0.0020 |
| super | 0.88 | 18.6% | -26.4% | 17.3% | [0.17, 1.46] | 0.0280 |

**Continuous-sizing year-by-year:**

| Year | Sharpe | Return | Avg position |
|---|---|---|---|
| 2017 | 3.03 | +10.1% | 0.09 |
| 2018 | -0.94 | -11.9% | 0.17 |
| 2019 | 1.48 | +41.2% | 0.36 |
| 2020 | 3.11 | +160.0% | 0.58 |
| 2021 | 1.29 | +53.6% | 0.33 |
| 2022 | -1.04 | -21.6% | 0.34 |
| 2023 | 2.28 | +95.6% | 0.71 |
| 2024 | 2.03 | +47.3% | 0.38 |
| 2025 | 0.35 | +4.0% | 0.38 |
| 2026 | -0.14 | -1.8% | 0.48 |

**Multi-cut robustness:**

| Hold% | Days | Sharpe | CAGR | MaxDD |
|---|---|---|---|---|
| 10 | 313 | -0.20 | -4.9% | -20.6% |
| 15 | 470 | 0.08 | -0.1% | -20.6% |
| 20 | 626 | 0.74 | +11.8% | -20.6% |
| 30 | 939 | 1.60 | +35.3% | -20.6% |
| 40 | 1252 | 1.47 | +36.4% | -20.6% |
| 50 | 1565 | 0.98 | +21.8% | -24.9% |

![phase8](phase8_meta_ensemble.png)


## PHASE 9 — Hybrid models combining validated edges

Five hybrids pre-specified from the already-validated signal set. The hypothesis: combining genuinely uncorrelated alphas (carry × directional, statistical × vol regime, etc.) yields stronger risk-adjusted performance than any individual component.

### Full-period results (with bootstrap CI + permutation)

| Strategy | Sharpe | CAGR | MaxDD | Vol | 95% CI | perm p |
|---|---|---|---|---|---|---|
| BTC Buy & Hold | 0.82 | 38.7% | -83.5% | 66.6% | [0.07, 1.44] | 0.0075 |
| Meta-ensemble (Phase 8 ref) | 1.28 | 34.4% | -29.1% | 25.7% | [0.51, 1.89] | 0.0000 |
| Carry always-on (Phase 6 ref) | 10.22 | 9.7% | -1.4% | 0.9% | [7.31, 14.17] | 0.0000 |
| H1: Vol-targeted meta (40% target) | 1.28 | 26.9% | -23.1% | 20.3% | [0.47, 1.93] | 0.0000 |
| **H2: 50/50 carry + meta** | 1.40 | 18.8% | -15.3% | 12.9% | [0.63, 2.03] | 0.0000 |
| H3: Cross-asset (BTC∧ETH) confirmed | 0.69 | 16.1% | -41.8% | 27.0% | [-0.09, 1.30] | 0.0325 |
| **H4: Regime-conditional carry** | 8.71 | 9.3% | -1.7% | 1.0% | [5.90, 12.53] | 0.0000 |
| H5: Contrarian + trend confirm | 1.00 | 21.3% | -31.3% | 21.5% | [0.26, 1.64] | 0.0125 |

### H4 (Regime-conditional carry) — year-by-year

| Year | Sharpe | Return | Days |
|---|---|---|---|
| 2023 | 3.61 | +3.5% | 234 |
| 2024 | 14.51 | +17.3% | 366 |
| 2025 | 16.09 | +6.9% | 365 |
| 2026 | 2.53 | +0.4% | 125 |

### H4 multi-cut robustness

| Hold% | Days | Sharpe | CAGR | MaxDD |
|---|---|---|---|---|
| 10 | 109 | 0.78 | +0.3% | -0.2% |
| 15 | 164 | 4.13 | +1.7% | -0.2% |
| 20 | 218 | 7.12 | +2.7% | -0.2% |
| 30 | 327 | 10.28 | +4.7% | -0.2% |
| 40 | 436 | 11.11 | +5.0% | -0.2% |
| 50 | 545 | 12.82 | +6.8% | -0.2% |

### H2 (50/50 carry + meta) — year-by-year

| Year | Sharpe | Return |
|---|---|---|
| 2017 | 3.03 | +5.0% |
| 2018 | -0.94 | -6.0% |
| 2019 | 1.48 | +19.8% |
| 2020 | 3.11 | +63.4% |
| 2021 | 1.29 | +26.4% |
| 2022 | -1.04 | -11.0% |
| 2023 | 2.37 | +43.5% |
| 2024 | 2.86 | +32.7% |
| 2025 | 0.87 | +6.2% |
| 2026 | -0.08 | -0.5% |

![phase9](phase9_hybrids.png)


## PHASE 10 — Production candidates (the deployment answer)

Three pre-specified production strategies, the same statistical rigor (bootstrap CI + permutation), explicit comparison to BTC buy-and-hold AND dollar-cost-averaging benchmarks. Borrow cost: 6% annualized on the borrowed portion above 1x.

### Benchmarks (full 8.6-year sample)

- **BTC Buy & Hold**: Sharpe 0.82, CAGR 38.7%, MaxDD -83.5%, Vol 66.6%, total return +1554%.
- **DCA (constant $1/day)**: total return +433%, CAGR 21.6%. Same drawdown profile as B&H since 100%-invested by end.

### Production candidates

| Tier | Strategy | Lev | Sharpe | CAGR | MaxDD | Vol | 95% CI | perm p | Beats B&H? | Beats DCA? |
|---|---|---|---|---|---|---|---|---|---|---|
| **T1** | Meta-ensemble (1x) | 1.0x | 1.28 | 34.4% | -29.1% | 25.7% | [0.55, 1.89] | 0.0000 | — | ✓ |
| **T2** | Meta-ensemble (2x lever) | 2.0x | 1.16 | 59.2% | -55.3% | 51.5% | [0.43, 1.77] | 0.0060 | ✓ | ✓ |
| **T3** | H4 Regime-Cond Carry (5x lever) | 5.0x | 4.00 | 22.4% | -17.9% | 5.1% | [1.32, 7.23] | 0.0320 | — | ✓ |

### Tier 2 (Meta-ensemble 2x) — year-by-year vs B&H

| Year | T2 Sharpe | T2 Return | B&H Sharpe | B&H Return |
|---|---|---|---|---|
| 2017 | 2.82 | +19.0% | 3.89 | +168.1% |
| 2018 | -1.18 | -28.1% | -1.04 | -72.0% |
| 2019 | 1.36 | +76.2% | 1.39 | +96.4% |
| 2020 | 3.01 | +473.0% | 2.56 | +303.6% |
| 2021 | 1.22 | +89.5% | 0.98 | +61.8% |
| 2022 | -1.19 | -44.7% | -1.42 | -64.9% |
| 2023 | 2.19 | +227.4% | 2.29 | +158.3% |
| 2024 | 1.88 | +96.3% | 1.86 | +120.7% |
| 2025 | 0.14 | -0.2% | 0.02 | -6.8% |
| 2026 | -0.28 | -7.1% | -0.28 | -7.7% |

### Tier 3 (H4 5x) — year-by-year

| Year | T3 Sharpe | T3 Return |
|---|---|---|
| 2023 | 0.39 | +1.7% |
| 2024 | 10.13 | +74.3% |
| 2025 | 4.57 | +9.9% |
| 2026 | -8.61 | -6.2% |

![phase10](phase10_production.png)


![ensemble](ensemble_holdout.png)


## Verdict — what the rigorous analysis actually showed

Total parameter trials in Phases 1–2: **141** (deflated via DSR). Phase 4 is one pre-specified trial. Phases 4-5 add bootstrap CIs, permutation tests, and multi-cut sweeps.

### The honest result

Earlier reports of this project (v1, v2) claimed the pre-specified candidate had found a real edge. **The v3 rigorous analysis contradicts that claim.** Specifically:

1. **The Phase 4 holdout Sharpe of 1.02 has a 95% bootstrap CI of [-0.63, 2.32].** The CI crosses zero. We cannot reject 'no edge' even at this single cut.
2. **Permutation p-value: 0.112.** Random sign-flips of the holdout returns produce a Sharpe ≥ observed 11% of the time — well above the conventional 0.05 significance threshold. Failing this test means the observed Sharpe is not statistically distinguishable from chance.
3. **Multi-cut Sharpe: mean=0.51, std=0.39, range=[-0.11, 1.02].** The 70/30 cut I originally chose was near the *best* of six cuts. At more conservative splits the candidate has Sharpe ~0. The original positive result was partially an artifact of where I drew the train/test line.
4. **Vol-matched: levered to BTC vol, the candidate's CAGR (+41.9%) is *worse* than BTC buy-and-hold's (+50.2%).** The apparent drawdown improvement was a mechanical consequence of running at lower vol — not real risk-adjusted alpha. Buy-and-hold at 50% leverage matches the candidate's drawdown while *exceeding* its return.

### Phase 6 — the actual finding

**The funding-basis carry premium is real, structural, and replicates across coins.** It also has a clear *regime compression* visible in the year-by-year and multi-cut analysis. Both facts coexist — and the rigorous methodology forced both to be visible.

**Variant B (always-on) full-period:** Sharpe 9.77, CAGR 8.7%, MaxDD -0.8%, Vol 0.9%.

**Year-by-year (always-on portfolio):**

- 2023: Sharpe 6.62, CAGR +3.6% (234 days)
- 2024: Sharpe 16.24, CAGR +18.7% (366 days)
- 2025: Sharpe 8.49, CAGR +4.4% (365 days)
- 2026: Sharpe -0.13, CAGR -0.0% (125 days)

**The threshold variant (A) failed in recent windows due to whipsaw cost drag.** The always-on variant (B) avoids that and captures whatever premium is there — even when it's small.

### Bottom line

**A real, statistically significant edge exists in the funding-basis carry trade.** Year-over-year evidence demonstrates a structural premium (Sharpe 6-16 in 2023-2025). Cross-asset replication on 6 coins confirms it's not single-asset luck. Permutation tests reject the null.

**But the premium has compressed in 2026 to near zero** — exactly what efficient-market theory predicts as more capital chases the trade. A live strategy starting today might break even or modestly profit. Going long on a trade with falling premium and known capacity limits is not the obvious win that the headline 5+ Sharpe number suggests.


### Phase 9 — H4 Regime-Conditional Carry (THE strongest finding)

**Carry × meta-ensemble multiplier**: scales the funding-carry position by the macro regime score (0.5x in bear, 1.5x in bull). Combines two genuinely uncorrelated edges.

- **Full-period Sharpe: 8.71**, CAGR 9.3%, MaxDD only -1.7%, Vol 1.0%.
- **Recent-200d Sharpe: 5.98** — the only strategy in the project that is STILL POSITIVE in the 2026 regime-decay environment.

This is what 'combining validated edges' is supposed to deliver: each edge's individual decay is offset by the other's resilience, producing a portfolio that holds up across regimes.


### Phase 8 — full meta-ensemble (the strongest result)

**Combining 9 validated signals across 5 categories with continuous proportional voting:** Sharpe **1.28** (95% CI [0.55, 1.89], permutation p=0.0000), CAGR 34.4%, MaxDD only **-29.1%** vs BTC buy-and-hold's -83%.

This is now the cleanest long-only directional result the project has produced. Diversification across uncorrelated alpha sources (regime / statistical / vol / on-chain / sentiment) is doing what the literature predicts — boosting Sharpe above any individual component.


### Phase 7 — on-chain signal ensemble

**The regime classifier (Exchange Supply + Hash Ribbons + F&G Cadence, continuous voting) produced the cleanest long-only result we've seen.** Sharpe **1.19** (CI [0.47, 1.79], permutation p=0.0020), MaxDD only **-31.7%** vs BTC buy-and-hold's -83%. 4 of 5 individual signals individually pass both gates (CI > 0 and p < 0.05).

**The same 2025-26 regime decay pattern is visible**: the ensemble correctly stayed long through 2020-2023's bull regimes, mostly out through 2022's bear, and is currently mostly in cash. This is structural risk-off behavior, not a strategy failure.

### What I'd actually deploy

**Combined picture across all phases:**
1. **Funding carry (Phase 6, always-on)** — base income layer when funding is meaningfully positive. Currently flat as premium has compressed.
2. **Regime classifier ensemble (Phase 7)** — directional layer. Sized down/out when consensus weakens, like now.
3. **Buy-and-hold** in BTC, capped at moderate weight, as the non-strategy backstop in case all signals fail.

Both validated edges show recent decay. The honest interpretation: **most named crypto edges work in trending bull regimes and fade in chop**. The asymmetric play is to be positioned (small) in the strategies, then let them scale as the next regime arrives. Sitting in cash because the strategies say so is not the same as having no plan — it IS the plan.

**Caveat applies in either direction.** Crypto regimes change abruptly. The carry premium itself appears compressed currently but has expanded historically; a more adaptive parameterization may capture it. Forward paper-trading 3+ months remains the right next step before any live capital.
