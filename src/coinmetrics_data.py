"""CoinMetrics community-API fetcher with parquet caching.

Free tier provides daily-frequency on-chain metrics back to BTC's genesis
for a curated set of ~32 metrics. The ones useful for signal generation:

  CapMVRVCur     MVRV ratio (market value / realized value)
  CapMrktCurUSD  Market cap (current supply × price)
  HashRate       Mean hash rate for the day
  AdrActCnt      Active addresses
  TxCnt          Transactions
  FlowInExUSD    USD value sent TO exchanges
  FlowOutExUSD   USD value withdrawn FROM exchanges
  SplyExNtv      Native units held on exchanges (supply on exchanges)
  SplyExUSD      USD value held on exchanges
  PriceUSD       Closing price (00:00 UTC next day, fixed)
  ROI30d         30-day total return

API: https://community-api.coinmetrics.io/v4/timeseries/asset-metrics
No auth required; 10 req/sec rate limit on community tier.
"""
from __future__ import annotations
import os
import time
import datetime as dt

import pandas as pd
import requests

CACHE_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "coinmetrics")
os.makedirs(CACHE_DIR, exist_ok=True)

BASE = "https://community-api.coinmetrics.io/v4"

# Curated list of free metrics that produce tradeable signals.
DEFAULT_METRICS = [
    "CapMVRVCur",
    "CapMrktCurUSD",
    "HashRate",
    "AdrActCnt",
    "TxCnt",
    "FlowInExUSD",
    "FlowOutExUSD",
    "SplyExNtv",
    "SplyExUSD",
    "PriceUSD",
]

ASSETS = {"BTC": "btc", "ETH": "eth"}


def _cache_path(asset: str, metrics: list[str]) -> str:
    key = "_".join(sorted(metrics))[:60]
    return os.path.join(CACHE_DIR, f"{asset}_{key}.parquet")


def fetch_metrics(asset_short: str, metrics: list[str] | None = None,
                   start_time: str = "2015-01-01",
                   refresh: bool = False) -> pd.DataFrame:
    """Fetch one or more metrics for an asset. Returns wide DataFrame
    indexed by date."""
    metrics = metrics or DEFAULT_METRICS
    cm_asset = ASSETS[asset_short]
    path = _cache_path(asset_short, metrics)
    if os.path.exists(path) and not refresh:
        return pd.read_parquet(path)

    print(f"  fetching CM {asset_short} {len(metrics)} metrics...")
    out_rows = []
    next_token = None
    while True:
        params = {
            "assets": cm_asset,
            "metrics": ",".join(metrics),
            "frequency": "1d",
            "start_time": start_time,
            "page_size": 10000,
            "format": "json",
        }
        if next_token:
            params["next_page_token"] = next_token
        r = requests.get(BASE + "/timeseries/asset-metrics",
                         params=params, timeout=30)
        if r.status_code != 200:
            print(f"    HTTP {r.status_code}: {r.text[:200]}")
            break
        body = r.json()
        rows = body.get("data", [])
        out_rows.extend(rows)
        next_token = body.get("next_page_token")
        if not next_token:
            break
        time.sleep(0.2)

    if not out_rows:
        df = pd.DataFrame()
    else:
        df = pd.DataFrame(out_rows)
        df["time"] = pd.to_datetime(df["time"]).dt.tz_localize(None).dt.normalize()
        df = df.set_index("time").sort_index()
        df = df.drop(columns=[c for c in ["asset"] if c in df.columns])
        for c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        df = df[~df.index.duplicated(keep="first")]
    df.to_parquet(path)
    print(f"    {len(df)} rows: "
          f"{df.index.min().date() if len(df) else '-'} -> "
          f"{df.index.max().date() if len(df) else '-'}")
    return df


def load_all(refresh: bool = False) -> dict[str, pd.DataFrame]:
    return {sym: fetch_metrics(sym, refresh=refresh) for sym in ASSETS}
