# OnChainMind Indicator Catalog — extracted from 29 articles

## Tier 1 — testable today with our existing data

### 1. Z-Score Probability Waves
- **Definition**: Z-score of price vs long-term mean, expressed in σ
- **Specific claims** (from "Bitcoin Just Hit a 92% Probability Zone"):
  - Buy at extreme red zones (deepest deviations) → **97% probability of profit 12 months later**
  - Buy at "first green flicker" (signal turning) → **77% win rate with avg ~230% 12-month return**
  - Mean-reversion gravitational center sits at long-term equilibrium
- **Status**: HIGHEST priority — most explicit quantitative claim

### 2. 200-Week Moving Average Anchor Strategy
- **Definition**: 200-week (1400-day) moving average of price
- **Specific claims** (from "Why Bitcoin Compounding Looks Wrong on Paper"):
  - 200wma has compounded at ~70%/yr over the past 10 years
  - Buying near the 200wma historically delivers **forward 12-month CAGRs of 40-70%**
  - The 200wma is "the shape of patience drawn on a chart"
- **Status**: Highly testable; we have BTC daily prices back to 2017-10

### 3. Yearly MA Regime Divider
- **Definition**: 365-day moving average of price
- **Specific claims** (from "How To Trade Bitcoin Inside A Bearish Regime"):
  - Above = bullish regime; below = bearish regime
  - "Long sustained periods either clearly above or clearly below this line"
  - Currently sits at $100,000
- **Status**: Trivial to implement

### 4. Power-Law / Log-Growth Curve
- **Definition**: Quadratic log-log regression: `log(price) ~ a + b*log(days_since_genesis) + c*log(days)^2`
- **Specific claims** (from "The Bitcoin Model Most People Ignore"):
  - Cuts through middle of every cycle/mania/bear since 2010
  - Includes a "small daily decay factor" (diminishing-returns adjustment)
  - Acts as structural fair-value baseline
- **Status**: Testable; days-since-2010-01-03 is well-defined

### 5. Volatility Compression "Loaded Spring"
- **Definition**: 7-day logarithmic-returns volatility, normalized
- **Specific claims** (from "A Violent Move Is Coming"):
  - Currently at 43 (historically low → "spring loading")
  - When metric dips this low, "doesn't linger for long"
  - Compressed vol → upcoming big move (direction unknown)
- **Status**: Testable

### 6. Volatility Directional Bias (VDB)
- **Definition**: Ratio of upside vol to downside vol over rolling window
- **Specific claims**:
  - "When the directional bias flips and holds, it usually remains consistent for a month or two"
  - Currently bullish → upside expansion likely
- **Status**: Testable; resolves the direction of the spring uncoiling

### 7. Composite Consolidation/Breakout Score
- **Definition**: Average of 4 sub-metrics:
  1. Volatility Ratio (short-term vol / long-term vol)
  2. Range Compression (daily H-L vs historical mean)
  3. Bollinger Band Squeeze (band width)
  4. Directional Clarity (return / abs-return mean)
- **Specific claims** (from "The Stat That Makes Bitcoin's Next Move Obvious"):
  - Bitcoin has spent **46% of its existence in consolidation** regimes
  - Average consolidation: ~30 days; average breakout: ~36 days
  - 2026 YTD: 84% in downside breakout (2nd most extreme reading ever)
  - 2017 anomaly: only 7% consolidation (parabolic year)
- **Status**: Testable

### 8. Resistance Trifecta (3-filter regime)
- **Definition**: 200-day MA AND 365-day MA AND STH Realized Price
- **Specific claim** (from "How Low Can Bitcoin Go"):
  - When price below ALL THREE simultaneously → statistically honest bearish regime
- **Status**: Partially testable; 2 of 3 filters are pure price (need STH realized price for full version)

## Tier 2 — testable with on-chain data we'd need to source

### 9. Investor Price + CVDD Floor Convergence
- **Definition**:
  - Investor Price = Realized Price minus miner-issued supply (cost basis of voluntary buyers)
  - CVDD = Cumulative Value-Days-Destroyed scaled by days-since-genesis × constant
- **Specific claims** (from "Reading the Floor"):
  - Investor Price has tagged or come within touching distance of cycle low in every major drawdown
  - Currently $49,700 (Investor Price)
  - Previous cycle bottom: $17,900 (Investor Price), price bottomed remarkably close
- **Need**: Realized cap & CDD data (Glassnode, CryptoQuant, or scraping)

### 10. LTH % Supply in Loss > 40-50%
- **Specific claims**:
  - Historical readings: 2015 ~50%, 2019 ~45%, 2022 ~40%
  - When 40-50% of LTH supply is at loss → late bear, accumulation zone
- **Need**: LTH cohort cost-basis data

### 11. % Total Supply in Profit < 50%
- **Specific claims** (from "How Low Can Bitcoin Go"):
  - "Historical bottoms typically form when only 40% to 50% of the total Bitcoin supply remains in profit"
- **Need**: Realized cap by-coin / UTXO data

### 12. Volume Profile Voids
- **Definition**: Histogram of cumulative volume by price level
- **Specific claims** (from "How Low Can Bitcoin Go"):
  - Below $90k was a "massive liquidity gap" → swift drop to $70k was "mathematically predictable"
  - Current cluster: $57-72k (where market has found acceptance)
- **Status**: Testable with our daily Volume × Close data, but daily aggregation loses precision

## Tier 3 — proprietary OCM composites

### 13. Bitcoin Ω-Score (Omega Score)
- **Definition**: Composite cycle-risk score 0-100%
- **Specific claims** (from "3 Rare Signals"):
  - Single-digit readings (e.g., 6%) → strongest historical accumulation setup
  - 30 days ago was over 20%, now 6% → big risk-off shift
- **Status**: OCM-proprietary; would need to reverse-engineer from their charts

### 14. Difficulty Fair Value Model
- **Definition**: Quadratic log-regression of mining difficulty vs price
- **Specific claims** (from "Two Models, One Question"):
  - Currently reads ~$69,000
  - Acts as mathematically-justified anchor
- **Status**: Testable if we get historical difficulty data (BlockChain.com or coin gecko)

### 15. Production Cost Model (Capriole-inspired)
- **Definition**: Marginal cost = ASIC efficiency × electricity cost × hashrate
- **Status**: Multiple assumed inputs; less identifiable

### 16. Kernel Envelope / Nadaraya-Watson Z-Envelope
- **Definition**: Non-parametric regression with adaptive bands using Gaussian weighting
- **Use**: Mean-reversion tool; touches of upper/lower band = statistical extremes
- **Status**: Buildable with scipy.stats; medium implementation effort

## Strategy framework (OCM's overall approach)

From the articles, their recommended framework is layered:
1. **Macro regime** (yearly MA divider) determines whether to lean bull or bear
2. **Cycle models** (power law, 200wma, MVRV bands) determine stage of cycle
3. **On-chain cost bases** (Investor Price, STH/LTH realized prices) define key support/resistance
4. **Statistical extremes** (Z-Score Probability Waves) define conviction-level entry/exit
5. **Vol regime** (compression / VDB) determines timing and directional bias

Their consistent theme: **never trade against the macro regime, but use mean-reversion within it for tactical entries**.
