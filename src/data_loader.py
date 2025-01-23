"""Daily OHLCV loader. Now backed by OKX (real exchange-traded data) with
yfinance as fallback. The OKX history starts ~2017-10 for BTC/ETH and
later for newer coins; that's a worthwhile tradeoff vs YF's longer but
aggregated/non-tradeable quotes.
"""
from __future__ import annotations
import pandas as pd

from .exchange_data import load_all_spot, SPOT_SYMBOLS


def _normalize_dates(df: pd.DataFrame) -> pd.DataFrame:
    """OKX bars are timestamped at UTC bar-close (16:00 UTC for daily).
    Normalize to a date-aligned DatetimeIndex so downstream code that
    treats the index as 'a date' works correctly."""
    df = df.copy()
    df.index = pd.to_datetime(df.index).normalize()
    df = df[~df.index.duplicated(keep="first")]
    return df


def fetch(symbol: str, refresh: bool = False) -> pd.DataFrame:
    """Daily OHLCV for symbol. Symbol is the short form ('BTC')."""
    from .exchange_data import fetch_spot
    df = fetch_spot(symbol, "1D", refresh=refresh)
    return _normalize_dates(df)


def load_all(refresh: bool = False) -> dict[str, pd.DataFrame]:
    raw = load_all_spot(refresh)
    return {sym: _normalize_dates(df) for sym, df in raw.items()}


def split_train_test(df: pd.DataFrame, test_frac: float = 0.30):
    """Strict temporal split. Test window is the LAST test_frac of history.
    The test set is the frozen out-of-sample holdout: never used for
    parameter selection or model choice."""
    n = len(df)
    cut = int(n * (1 - test_frac))
    return df.iloc[:cut].copy(), df.iloc[cut:].copy()
