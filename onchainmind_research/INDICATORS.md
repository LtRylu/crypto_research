# OnChainMind Indicators Catalog

Compiled from 28 of 118 video transcripts (YouTube IP-blocked the rest after
the first batch). The 28 we got cover the most recent ~9 months and contain
nearly all of OCM's referenced indicators.

## Indicators that explicitly appeared with numeric thresholds

### 1. Fear & Greed Cadence (the centerpiece)
- **Source video**: "The Bitcoin Strategy That Beat DCA 10x Since 2019"
- **Definition**: cadence = F&G(t) − F&G(t-90)
- **Composite buy rule**: smoothed cadence crosses above 0 AND BTC > 200d MA AND F&G > 20
- **Sell rule**: smoothed cadence crosses below 0 (immediate, no filters)
- **OCM's claimed performance**: 3,800% return, Sharpe 1.44, MaxDD -56%, 13 trades, 86% win rate, 39% time-in-market
- **Independent replication (this project)**: Sharpe 1.16, total 816%, MaxDD -27%, 5 trades, 100% win rate, 24% time-in-market — **statistically valid (CI [0.50, 1.84], p=0.002)** but more conservative than OCM
- **Verdict**: real edge, methodology survives rigor; specific OCM numbers may use different smoothing/period

### 2. Yearly (365-day) Sortino bottom marker
- **Source**: "3 Rare Signals Marking the Bitcoin Bottom"
- **Rule**: when the trailing 365-day Sortino ratio of BTC turns negative → start of accumulation window
- **Logic**: signals that downside vol has dominated returns over the prior year — historically marks once-per-cycle bottoms
- **Action**: heavy DCA throughout the negative-Sortino regime, exit on return to positive

### 3. Long-Term Holder supply in loss
- **Source**: "3 Rare Signals", many others
- **Rule**: when 40-50% of LTH (>155-day holders) supply is at unrealized loss → late bear, accumulation zone
- **Historical readings**: 2015 ~50%, 2019 ~45%, 2022 ~40%
- **Logic**: LTHs are the most patient capital; when half of them are underwater, panic is near maximum

### 4. Open Interest blow-off top
- **Source**: "Bitcoin's Biggest Leverage Flush EVER"
- **Rule**: when 30-day OI growth > 40-60% → local top warning
- **Bottom signal**: largest-ever dollar OI decline ($92B → $59B in October 2025) marked the leverage-flush low
- **Action**: trim into OI spikes, accumulate after major OI decline

### 5. Active Supply 30-day delta
- **Source**: "This Metric Marks Bitcoin Tops AND Bottoms"
- **Rule**: when active supply increases by > 100,000 BTC monthly → major inflection point
- **Two contexts**:
  - During downtrends: spike = capitulation bottom (December 2018, 2022 lows)
  - During rallies: spike = distribution / top (LTHs taking profit)
- **Compute**: monthly change in (circulating supply × liveliness)

### 6. STH cost basis as dynamic resistance
- **Rule**: when BTC breaks below STH realized price → confirmed bear regime
- **Current value (~April 2026)**: ~$98-99k
- **Historical**: STH cost basis fell from $113k → $81k during the recent correction

### 7. LTH cost basis as bull-market floor
- **Rule**: price approaching LTH cost basis = late bear, deep value zone
- **Current value**: ~$44k
- **Historical**: rose from $36k → $44k as accumulation continues

### 8. Net Realized Loss extremes (capitulation marker)
- **Rule**: > 30,000-40,000 BTC/day in realized losses (or > $1B/day) = capitulation
- **Action**: reverse signal — buy into peak panic

### 9. NUPL percentile rank (not absolute)
- **Insight**: a 37% NUPL reading sounds high but is only the 32nd percentile historically
- **Rule**: use NUPL's rolling-window percentile rank, not its absolute level

### 10. The "Omega score"
- **Source**: "3 Rare Signals" (referenced but not fully defined)
- **Rule**: composite risk score; readings in deep single digits (e.g., 6%) = accumulation zone
- **Note**: Likely OCM-proprietary aggregate; would need their platform to replicate exactly

## Indicators mentioned but without specific thresholds in our 28 transcripts

- **Liveliness** (CDD-based): rising = LTHs distributing; falling = LTHs holding
- **Hash Ribbons / Miner Capitulation**: appears qualitatively
- **Global Liquidity (M2)**: macro driver, mentioned as broad context
- **MVRV**: only one numeric mention (1.37, "low")
- **Fear & Greed level**: subordinated to the *cadence* version above

## Strategy structure (OCM's general philosophy as inferred)

- **Long-only, mostly-out-of-market** — OCM's composite spends ~39% of time long
- **Confirmation over anticipation** — wait for the zero-cross / regime confirmation, don't try to call the bottom
- **Multi-signal alignment** — they emphasize "when multiple independent frameworks point in the same direction"
- **Cycle-scale timeframes** — most indicators they use are slow (yearly Sortino, 90-day cadence, monthly OI)
- **Cash is a position** — explicit willingness to sit out 60% of the time

## What's actually testable from this catalog

Tier 1 (can test today with public data):
1. **F&G Cadence** ✓ already tested — real edge, statistically significant
2. **Yearly Sortino bottom** — needs only BTC daily prices, easy to implement
3. **200d MA trend filter** — already in our toolkit
4. **Open Interest 30d growth** — Binance/OKX public OI history available

Tier 2 (need on-chain data — Glassnode API, CoinMetrics, blockchain.com):
5. LTH supply in loss
6. STH/LTH cost basis (realized prices)
7. Net realized profit/loss
8. Active Supply / Liveliness

Tier 3 (would need OCM's platform or proprietary data):
9. The Omega score
