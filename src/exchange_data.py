"""OKX public API data fetcher with parquet caching.

Why OKX over Yahoo Finance:
- Real exchange-tradeable bid/ask-derived OHLC, not aggregated estimates
- Provides spot, perp swap, AND funding rates from one venue (consistent
  symbology, same clock, no cross-source alignment problems)
- Public read endpoints work without authentication

Why OKX over Binance:
- Binance.com is geo-blocked from US locations; Binance.US has thinner
  history. OKX public data is reachable everywhere we tested.

Endpoints used (all public, no auth):
- /api/v5/market/history-candles  (spot + swap OHLCV, 100/req, paginated)
- /api/v5/public/funding-rate-history  (8h funding rates, 100/req)

Caching: parquet under data/okx/ for speed.
"""
from __future__ import annotations
import os
import time
import datetime as dt
from typing import Optional

import pandas as pd
import requests

CACHE_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "okx")
os.makedirs(CACHE_DIR, exist_ok=True)

BASE = "https://www.okx.com"
RATE_LIMIT_SLEEP = 0.10  # 10 req/sec is well under OKX's public limit

# The 6-coin universe. OKX symbology uses dashes.
SPOT_SYMBOLS = {
    "BTC": "BTC-USDT",
    "ETH": "ETH-USDT",
    "XRP": "XRP-USDT",
    "ADA": "ADA-USDT",
    "DOGE": "DOGE-USDT",
    "SOL": "SOL-USDT",
}
SWAP_SYMBOLS = {sym: f"{sym}-USDT-SWAP" for sym in SPOT_SYMBOLS}


def _paginate(endpoint: str, params: dict, after_key: str = "after",
              ts_extractor=lambda row: int(row[0])) -> list:
    """Paginate OKX endpoint backwards from now to exhaust history.

    OKX returns max 100 rows per call, descending order, so we walk back
    using the oldest row's timestamp as the next 'after' bound.
    """
    out = []
    current_after = None
    consecutive_empty = 0
    while True:
        p = dict(params)
        if current_after is not None:
            p[after_key] = str(current_after)
        r = requests.get(BASE + endpoint, params=p, timeout=15)
        if r.status_code != 200:
            print(f"  [{endpoint}] HTTP {r.status_code}: {r.text[:120]}")
            break
        body = r.json()
        if body.get("code") != "0":
            print(f"  [{endpoint}] err: {body.get('msg')}")
            break
        rows = body.get("data", [])
        if not rows:
            consecutive_empty += 1
            if consecutive_empty >= 2:
                break
            time.sleep(RATE_LIMIT_SLEEP * 2)
            continue
        out.extend(rows)
        oldest_ts = min(ts_extractor(r) for r in rows)
        if current_after is not None and oldest_ts >= current_after:
            break  # no progress, exhausted
        current_after = oldest_ts
        consecutive_empty = 0
        time.sleep(RATE_LIMIT_SLEEP)
    return out


def _candles_to_df(rows: list) -> pd.DataFrame:
    """Convert OKX candle rows to OHLCV DataFrame indexed by date."""
    if not rows:
        return pd.DataFrame()
    cols = ["ts", "Open", "High", "Low", "Close", "Volume",
            "VolumeCcy", "VolumeCcyQuote", "Confirm"]
    df = pd.DataFrame(rows, columns=cols[:len(rows[0])])
    df["ts"] = pd.to_datetime(df["ts"].astype("int64"), unit="ms", utc=True)
    df = df.set_index("ts").sort_index()
    df.index = df.index.tz_convert(None)  # drop tz for compatibility
    for c in ("Open", "High", "Low", "Close", "Volume"):
        df[c] = pd.to_numeric(df[c])
    df = df[["Open", "High", "Low", "Close", "Volume"]]
    df = df[~df.index.duplicated(keep="first")]
    return df


def _fetch_candles(inst_id: str, bar: str = "1D") -> pd.DataFrame:
    """Fetch full available history for a symbol+bar."""
    rows = _paginate("/api/v5/market/history-candles",
                     {"instId": inst_id, "bar": bar, "limit": "100"})
    return _candles_to_df(rows)


def fetch_spot(symbol: str, bar: str = "1D", refresh: bool = False
               ) -> pd.DataFrame:
    """Cached fetch of OKX spot OHLCV. symbol is short ('BTC'), bar like '1D'."""
    inst = SPOT_SYMBOLS[symbol]
    path = os.path.join(CACHE_DIR, f"spot_{symbol}_{bar}.parquet")
    if os.path.exists(path) and not refresh:
        return pd.read_parquet(path)
    print(f"  fetching OKX spot {inst} {bar}...")
    df = _fetch_candles(inst, bar)
    df.to_parquet(path)
    print(f"    {len(df)} rows: {df.index.min().date()} -> "
          f"{df.index.max().date()}")
    return df


def fetch_swap(symbol: str, bar: str = "1D", refresh: bool = False
               ) -> pd.DataFrame:
    """Cached fetch of OKX perpetual swap OHLCV."""
    inst = SWAP_SYMBOLS[symbol]
    path = os.path.join(CACHE_DIR, f"swap_{symbol}_{bar}.parquet")
    if os.path.exists(path) and not refresh:
        return pd.read_parquet(path)
    print(f"  fetching OKX swap {inst} {bar}...")
    df = _fetch_candles(inst, bar)
    df.to_parquet(path)
    print(f"    {len(df)} rows: {df.index.min().date()} -> "
          f"{df.index.max().date()}")
    return df


def fetch_funding_okx(symbol: str, refresh: bool = False) -> pd.DataFrame:
    """OKX funding rate history. Note: OKX caps public history to ~3 months.
    Use fetch_funding_hyperliquid for the deeper series."""
    inst = SWAP_SYMBOLS[symbol]
    path = os.path.join(CACHE_DIR, f"funding_okx_{symbol}.parquet")
    if os.path.exists(path) and not refresh:
        return pd.read_parquet(path)
    rows = _paginate("/api/v5/public/funding-rate-history",
                     {"instId": inst, "limit": "100"},
                     ts_extractor=lambda r: int(r["fundingTime"]))
    if not rows:
        df = pd.DataFrame()
    else:
        df = pd.DataFrame(rows)
        df["fundingTime"] = pd.to_datetime(df["fundingTime"].astype("int64"),
                                           unit="ms", utc=True)
        df = df.set_index("fundingTime").sort_index()
        df.index = df.index.tz_convert(None)
        df["funding_rate"] = pd.to_numeric(df["fundingRate"])
        df = df[["funding_rate"]]
        df = df[~df.index.duplicated(keep="first")]
    df.to_parquet(path)
    return df


HYPERLIQUID = "https://api.hyperliquid.xyz/info"


def fetch_funding_hyperliquid(symbol: str, refresh: bool = False
                               ) -> pd.DataFrame:
    """Cached fetch of Hyperliquid hourly funding rate history.

    Hyperliquid is a perpetual DEX with public funding history back to
    May 2023 for major coins. Hourly cadence (vs OKX's 8h). Returns
    DataFrame indexed by funding time with one column 'funding_rate'.

    funding_rate is per-hour. Annualized rate = funding_rate * 24 * 365.
    """
    path = os.path.join(CACHE_DIR, f"funding_hl_{symbol}.parquet")
    if os.path.exists(path) and not refresh:
        return pd.read_parquet(path)

    print(f"  fetching Hyperliquid funding {symbol}...")
    out = []
    start = 1577836800000  # 2020-01-01, well before Hyperliquid existed
    end = int(time.time() * 1000)
    consecutive_429 = 0
    while True:
        body = {"type": "fundingHistory", "coin": symbol,
                "startTime": start, "endTime": end}
        r = requests.post(HYPERLIQUID, json=body, timeout=20)
        if r.status_code == 429:
            consecutive_429 += 1
            if consecutive_429 > 5:
                print(f"    persistent 429 — giving up on {symbol}")
                break
            backoff = 5 * consecutive_429
            print(f"    429 rate-limited, backing off {backoff}s")
            time.sleep(backoff)
            continue
        if r.status_code != 200:
            print(f"    HTTP {r.status_code}: {r.text[:120]}")
            break
        consecutive_429 = 0
        data = r.json()
        if not data:
            break
        out.extend(data)
        last_ts = max(int(d["time"]) for d in data)
        if last_ts <= start:
            break
        start = last_ts + 1
        if len(data) < 500:
            break
        time.sleep(0.5)  # gentler pacing for Hyperliquid

    if not out:
        df = pd.DataFrame()
    else:
        df = pd.DataFrame(out)
        df["time"] = pd.to_datetime(df["time"].astype("int64"),
                                    unit="ms", utc=True)
        df = df.set_index("time").sort_index()
        df.index = df.index.tz_convert(None)
        df["funding_rate"] = pd.to_numeric(df["fundingRate"])
        df = df[["funding_rate"]]
        df = df[~df.index.duplicated(keep="first")]
    df.to_parquet(path)
    print(f"    {len(df)} rows: "
          f"{df.index.min().date() if len(df) else '-'} -> "
          f"{df.index.max().date() if len(df) else '-'}")
    return df


def fetch_hyperliquid_candles(symbol: str, interval: str = "1d",
                               refresh: bool = False) -> pd.DataFrame:
    """Cached fetch of Hyperliquid PERP candles. Hyperliquid is where our
    funding-rate history comes from, so its perp prices are the
    consistent counterparty for that funding when modeling the basis
    leg of a carry trade."""
    path = os.path.join(CACHE_DIR, f"hl_perp_{symbol}_{interval}.parquet")
    if os.path.exists(path) and not refresh:
        return pd.read_parquet(path)
    print(f"  fetching Hyperliquid perp candles {symbol} {interval}...")
    out = []
    start = 1577836800000
    end = int(time.time() * 1000)
    while True:
        body = {"type": "candleSnapshot",
                "req": {"coin": symbol, "interval": interval,
                        "startTime": start, "endTime": end}}
        r = requests.post(HYPERLIQUID, json=body, timeout=20)
        if r.status_code != 200:
            print(f"    HTTP {r.status_code}: {r.text[:120]}")
            break
        data = r.json()
        if not data:
            break
        out.extend(data)
        last_ts = max(int(d["t"]) for d in data)
        if last_ts <= start:
            break
        start = last_ts + 1
        if len(data) < 5000:
            break
        time.sleep(0.5)

    if not out:
        df = pd.DataFrame()
    else:
        df = pd.DataFrame(out)
        df["t"] = pd.to_datetime(df["t"].astype("int64"), unit="ms", utc=True)
        df = df.set_index("t").sort_index()
        df.index = df.index.tz_convert(None)
        df = df.rename(columns={"o": "Open", "h": "High", "l": "Low",
                                "c": "Close", "v": "Volume"})
        for c in ("Open", "High", "Low", "Close", "Volume"):
            df[c] = pd.to_numeric(df[c])
        df = df[["Open", "High", "Low", "Close", "Volume"]]
        df = df[~df.index.duplicated(keep="first")]
    df.to_parquet(path)
    print(f"    {len(df)} rows: "
          f"{df.index.min().date() if len(df) else '-'} -> "
          f"{df.index.max().date() if len(df) else '-'}")
    return df


def load_all_spot(refresh: bool = False) -> dict[str, pd.DataFrame]:
    return {sym: fetch_spot(sym, "1D", refresh) for sym in SPOT_SYMBOLS}


def load_all_funding(refresh: bool = False) -> dict[str, pd.DataFrame]:
    """Returns Hyperliquid hourly funding for all symbols (deeper history
    than OKX). Resample callers to lower frequency as needed."""
    return {sym: fetch_funding_hyperliquid(sym, refresh)
            for sym in SPOT_SYMBOLS}
