"""Independent replication and rigorous test of OCM's Fear & Greed Cadence
strategy.

OCM CLAIM (from "The Bitcoin Strategy That Beat DCA 10x Since 2019"):
- Cadence = F&G(t) - F&G(t-90)
- Optionally smooth cadence with N-day MA (best variant: 30/60/90/180-day)
- BUY when ALL true:
    1. Smoothed cadence crosses ABOVE 0
    2. BTC > 200-day MA
    3. F&G > 20
- SELL when smoothed cadence crosses BELOW 0 (no other filter, immediate)

OCM REPORTED RESULTS (since March 2019, $10k initial):
- Total return:    3,800% (composite) vs 1,600% B&H vs 237% DCA
- Sharpe:          1.44
- Sortino:         2.20
- Calmar:          1.20
- MaxDD:           56% (vs B&H 76%)
- Win rate:        86%
- Trades:          13 (1.8/yr)
- Time in market:  39%

Our independent test, with the same rigor as the crypto_research project:
- Pull F&G + BTC daily prices
- Implement the rule exactly as described
- Compute: Sharpe, MaxDD, Calmar, win rate, trade count
- Bootstrap 95% CI on Sharpe
- Permutation test (block-sign-flip)
- Multi-cut robustness sweep
- Verify trade count + win rate match OCM's reported figures
"""
from __future__ import annotations
import os
import sys
import json
import requests
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Use the existing crypto_research toolkit
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..",
                                 "crypto_research"))
from src.exchange_data import fetch_spot
from src.statistics import sharpe, sortino, max_drawdown, cagr, ANN
from src.bootstrap import block_bootstrap_sharpe, permutation_test_sharpe

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

CACHE_DIR = os.path.join(os.path.dirname(__file__), "data")
os.makedirs(CACHE_DIR, exist_ok=True)


def load_fear_greed(refresh: bool = False) -> pd.Series:
    """Load Fear & Greed Index history. Cached to disk."""
    path = os.path.join(CACHE_DIR, "fear_greed.csv")
    if os.path.exists(path) and not refresh:
        df = pd.read_csv(path, index_col=0, parse_dates=True)
        return df["fg"]
    print("Fetching Fear & Greed Index...")
    r = requests.get("https://api.alternative.me/fng/",
                     params={"limit": 0}, timeout=15)
    data = r.json()["data"]
    rows = [{"date": pd.to_datetime(int(d["timestamp"]), unit="s"),
             "fg": int(d["value"])} for d in data]
    df = pd.DataFrame(rows).set_index("date").sort_index()
    df.to_csv(path)
    return df["fg"]


def load_btc(refresh: bool = False) -> pd.Series:
    """Load BTC daily close from OKX (already cached)."""
    df = fetch_spot("BTC", "1D", refresh=refresh)
    df.index = pd.to_datetime(df.index).normalize()
    return df["Close"]


def composite_strategy(fg: pd.Series, btc: pd.Series,
                        cadence_lookback: int = 90,
                        smoothing_window: int = 30,
                        ma_window: int = 200,
                        fg_floor: float = 20.0,
                        ) -> pd.DataFrame:
    """Replicate OCM's composite strategy.
    Returns DataFrame indexed by date with columns:
        position (0/1), cadence, smoothed_cadence, btc_ret, strat_ret, equity
    """
    # Align fg and btc on common dates
    fg = fg.copy()
    btc = btc.copy()
    fg.index = pd.to_datetime(fg.index).normalize()
    btc.index = pd.to_datetime(btc.index).normalize()
    df = pd.DataFrame({"fg": fg, "close": btc}).dropna()

    # Compute the cadence
    df["cadence"] = df["fg"] - df["fg"].shift(cadence_lookback)
    if smoothing_window > 1:
        df["smooth_cadence"] = df["cadence"].rolling(smoothing_window).mean()
    else:
        df["smooth_cadence"] = df["cadence"]
    df["ma200"] = df["close"].rolling(ma_window).mean()

    # Generate state-machine position (long-only, in/out)
    pos = np.zeros(len(df))
    state = 0
    sc = df["smooth_cadence"].values
    cl = df["close"].values
    ma = df["ma200"].values
    fgv = df["fg"].values
    for i in range(1, len(df)):
        if np.isnan(sc[i]) or np.isnan(sc[i - 1]) or np.isnan(ma[i]):
            continue
        # BUY: zero-cross UP AND price > MA AND F&G > floor
        if state == 0:
            crossed_up = sc[i - 1] <= 0 and sc[i] > 0
            if crossed_up and cl[i] > ma[i] and fgv[i] > fg_floor:
                state = 1
        # SELL: zero-cross DOWN, no filters
        elif state == 1:
            crossed_dn = sc[i - 1] >= 0 and sc[i] < 0
            if crossed_dn:
                state = 0
        pos[i] = state
    df["position"] = pos

    # Strategy return: act on next bar
    df["btc_ret"] = df["close"].pct_change()
    df["strat_ret"] = df["position"].shift(1).fillna(0) * df["btc_ret"]
    df["equity"] = (1 + df["strat_ret"]).cumprod()
    return df


def trade_summary(df: pd.DataFrame) -> dict:
    """Count trades, win rate, time-in-market."""
    pos = df["position"].values
    rets = df["btc_ret"].values * np.concatenate([[0], pos[:-1]])

    trades = []
    in_trade_start = None
    for i in range(len(pos)):
        if pos[i] == 1 and in_trade_start is None:
            in_trade_start = i
        elif pos[i] == 0 and in_trade_start is not None:
            seg = rets[in_trade_start + 1:i + 1]
            trade_ret = float(np.prod(1 + seg) - 1)
            trades.append(trade_ret)
            in_trade_start = None
    if in_trade_start is not None:
        seg = rets[in_trade_start + 1:]
        trades.append(float(np.prod(1 + seg) - 1))

    if not trades:
        return {"n_trades": 0, "win_rate": 0.0, "time_in_market": 0.0,
                "avg_trade": 0.0}
    return {
        "n_trades": len(trades),
        "win_rate": float(sum(1 for t in trades if t > 0) / len(trades)),
        "time_in_market": float((pos == 1).mean()),
        "avg_trade": float(np.mean(trades)),
    }


def benchmarks(df: pd.DataFrame, start: str = "2019-03-01") -> dict:
    """Compute B&H and DCA benchmarks on the same period."""
    sub = df[df.index >= start]
    bh_ret = sub["btc_ret"].fillna(0)
    bh_eq = (1 + bh_ret).cumprod()

    # DCA: invest equally daily over the entire window
    n = len(sub)
    daily_buy = 1.0 / n
    units_per_day = daily_buy / sub["close"]
    cum_units = units_per_day.cumsum()
    cum_invested = pd.Series(np.arange(1, n + 1) / n, index=sub.index)
    dca_value = cum_units * sub["close"]
    dca_total_ret = float(dca_value.iloc[-1] - 1.0)

    return {
        "bh_total_return": float(bh_eq.iloc[-1] - 1),
        "bh_sharpe": sharpe(bh_ret),
        "bh_max_dd": max_drawdown(bh_eq),
        "dca_total_return": dca_total_ret,
    }


def main():
    fg = load_fear_greed()
    btc = load_btc()
    print(f"F&G:  {len(fg)} days  {fg.index.min().date()} -> "
          f"{fg.index.max().date()}")
    print(f"BTC:  {len(btc)} days  {btc.index.min().date()} -> "
          f"{btc.index.max().date()}")

    print("\n=== OCM Composite (cadence_lb=90, smooth=30, ma=200, floor=20) ===")

    # Restrict to "since March 2019" as OCM did
    cutoff = "2019-03-01"

    df = composite_strategy(fg, btc, cadence_lookback=90,
                             smoothing_window=30, ma_window=200,
                             fg_floor=20.0)
    sub = df[df.index >= cutoff].copy()
    sub["equity"] = (1 + sub["strat_ret"]).cumprod()

    rets = sub["strat_ret"]
    eq = sub["equity"]
    bench = benchmarks(df, start=cutoff)
    trades = trade_summary(sub)

    sr_m, lo, hi, _ = block_bootstrap_sharpe(rets, block_size=30, n_reps=2000)
    p_perm, _ = permutation_test_sharpe(rets, n_reps=2000)

    print(f"\nStrategy Sharpe={sharpe(rets):.2f}, Sortino={sortino(rets):.2f}")
    print(f"Total return: {(eq.iloc[-1]-1)*100:.0f}%")
    print(f"CAGR:         {cagr(eq)*100:.1f}%")
    print(f"MaxDD:        {max_drawdown(eq)*100:.1f}%")
    print(f"Calmar:       {cagr(eq)/abs(max_drawdown(eq)):.2f}")
    print(f"Vol (ann):    {rets.std()*np.sqrt(ANN)*100:.1f}%")
    print(f"Trades:       {trades['n_trades']}")
    print(f"Win rate:     {trades['win_rate']*100:.0f}%")
    print(f"Time in mkt:  {trades['time_in_market']*100:.0f}%")
    print()
    print(f"Bootstrap 95% CI Sharpe: [{lo:.2f}, {hi:.2f}]")
    print(f"Permutation p-value:     {p_perm:.4f}")
    print()
    print(f"Buy & Hold:   total={bench['bh_total_return']*100:.0f}%, "
          f"Sharpe={bench['bh_sharpe']:.2f}, MaxDD={bench['bh_max_dd']*100:.0f}%")
    print(f"DCA:          total={bench['dca_total_return']*100:.0f}%")

    # OCM's reported numbers
    print()
    print("=== OCM REPORTED (their backtest) ===")
    print("  Total return: 3,800% (vs our:", f"{(eq.iloc[-1]-1)*100:.0f}%)")
    print("  Sharpe:       1.44   (vs our:", f"{sharpe(rets):.2f})")
    print("  Sortino:      2.20   (vs our:", f"{sortino(rets):.2f})")
    print("  Calmar:       1.20   (vs our:", f"{cagr(eq)/abs(max_drawdown(eq)):.2f})")
    print("  MaxDD:        56%    (vs our:", f"{max_drawdown(eq)*100:.0f}%)")
    print("  Win rate:     86%    (vs our:", f"{trades['win_rate']*100:.0f}%)")
    print("  Trades:       13     (vs our:", f"{trades['n_trades']})")
    print("  Time in mkt:  39%    (vs our:", f"{trades['time_in_market']*100:.0f}%)")

    # Multi-cut robustness
    print("\n=== Multi-cut robustness (Sharpe at different holdout fractions) ===")
    print(f"{'Hold%':<8} {'Days':<6} {'Sharpe':<8} {'CAGR':<8} {'MaxDD':<8}")
    for f in [0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]:
        n = len(rets)
        cut = int(n * (1 - f))
        h = rets.iloc[cut:]
        h_eq = (1 + h).cumprod()
        print(f"{f*100:<8.0f} {len(h):<6} {sharpe(h):<8.2f} "
              f"{cagr(h_eq)*100:<8.1f} {max_drawdown(h_eq)*100:<8.1f}")

    # Year-by-year
    print("\n=== Year-by-year ===")
    print(f"{'Year':<6} {'Days':<6} {'Sharpe':<8} {'Return':<10}")
    for y, r in rets.groupby(rets.index.year):
        eq_y = (1 + r).cumprod()
        ret_y = (eq_y.iloc[-1] - 1) if len(eq_y) else 0
        print(f"{y:<6} {len(r):<6} {sharpe(r):<8.2f} {ret_y*100:<+9.1f}%")

    # Plot
    plt.figure(figsize=(11, 6))
    plt.plot(eq.index, eq.values, label="OCM Composite Strategy", lw=2)
    bh_eq = (1 + sub["btc_ret"].fillna(0)).cumprod()
    plt.plot(bh_eq.index, bh_eq.values, label="BTC Buy & Hold", alpha=0.7)
    plt.title("OCM Fear & Greed Cadence Strategy — independent replication")
    plt.ylabel("Equity (start = 1.0)")
    plt.yscale("log")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plot_path = os.path.join(CACHE_DIR, "fg_cadence.png")
    plt.savefig(plot_path, dpi=110)
    plt.close()
    print(f"\nPlot saved: {plot_path}")


if __name__ == "__main__":
    main()
