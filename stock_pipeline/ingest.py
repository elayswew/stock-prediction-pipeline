"""Extract daily OHLCV prices from yfinance and land them as raw Parquet, one folder per symbol."""
import logging
import shutil
from pathlib import Path

import pandas as pd

from .retry import retry

log = logging.getLogger(__name__)

RAW_COLUMNS = ["Date", "Symbol", "Open", "High", "Low", "Close", "Volume"]


class EmptyDataError(RuntimeError):
    """yfinance returns an empty frame instead of raising when a download fails."""


@retry(max_attempts=3, base_delay=2.0)
def fetch_prices(symbol: str, period: str = "5y") -> pd.DataFrame:
    import yfinance as yf

    df = yf.Ticker(symbol).history(period=period, auto_adjust=True)
    if df.empty:
        raise EmptyDataError(f"no rows returned for {symbol}")
    return normalize(df, symbol)


def normalize(df: pd.DataFrame, symbol: str) -> pd.DataFrame:
    df = df.reset_index()
    df["Date"] = pd.to_datetime(df["Date"]).dt.tz_localize(None).dt.normalize()
    df["Symbol"] = symbol.upper()
    df["Volume"] = df["Volume"].astype("int64")
    return df[RAW_COLUMNS]


def write_raw(df: pd.DataFrame, raw_dir: Path) -> Path:
    """Overwrite this symbol's partition only, so a rerun never duplicates rows
    and one symbol can be reloaded without touching the others."""
    symbol = df["Symbol"].iloc[0]
    out = Path(raw_dir) / f"Symbol={symbol}"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    # Spark cannot read pandas' default nanosecond timestamps; write microseconds.
    df.drop(columns="Symbol").to_parquet(out / "prices.parquet", index=False,
                                         coerce_timestamps="us", allow_truncated_timestamps=True)
    return out


def ingest(symbols, raw_dir: Path, period: str = "5y", fetch=fetch_prices) -> dict:
    """Ingest each symbol independently. Returns {"ok": [...], "failed": {symbol: error}}."""
    result = {"ok": [], "failed": {}}
    for symbol in symbols:
        try:
            df = fetch(symbol, period)
            write_raw(df, raw_dir)
            result["ok"].append(symbol)
            log.info("ingested %s: %d rows", symbol, len(df))
        except Exception as exc:  # keep going; one bad symbol shouldn't block the rest
            result["failed"][symbol] = str(exc)
            log.error("ingest failed for %s: %s", symbol, exc)
    return result
