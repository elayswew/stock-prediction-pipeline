import pandas as pd
import pytest

from stock_pipeline.ingest import ingest, normalize, write_raw
from stock_pipeline.retry import retry
from tests.conftest import make_prices


def test_retry_succeeds_after_transient_failures():
    calls, sleeps = [], []

    @retry(max_attempts=3, base_delay=1.0, sleep=sleeps.append)
    def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise ConnectionError("timeout")
        return "ok"

    assert flaky() == "ok"
    assert sleeps == [1.0, 2.0]  # exponential backoff


def test_retry_gives_up_and_raises():
    @retry(max_attempts=2, base_delay=0, sleep=lambda _: None)
    def always_fails():
        raise ConnectionError("down")

    with pytest.raises(ConnectionError):
        always_fails()


def test_one_failed_symbol_does_not_block_others(tmp_path):
    def fake_fetch(symbol, period):
        if symbol == "BAD":
            raise RuntimeError("no data")
        return make_prices(symbol, n=30)

    result = ingest(["AAPL", "BAD", "MSFT"], tmp_path, fetch=fake_fetch)
    assert result["ok"] == ["AAPL", "MSFT"]
    assert set(result["failed"]) == {"BAD"}
    assert sorted(p.name for p in tmp_path.iterdir()) == ["Symbol=AAPL", "Symbol=MSFT"]


def test_rerun_overwrites_instead_of_duplicating(tmp_path):
    write_raw(make_prices("AAPL", n=30), tmp_path)
    write_raw(make_prices("AAPL", n=30), tmp_path)
    write_raw(make_prices("MSFT", n=10), tmp_path)
    df = pd.read_parquet(tmp_path)
    assert df["Symbol"].astype(str).value_counts().to_dict() == {"AAPL": 30, "MSFT": 10}


def test_normalize_strips_timezone_and_time():
    raw = pd.DataFrame(
        {"Open": [1.0], "High": [2.0], "Low": [0.5], "Close": [1.5], "Volume": [100.0],
         "Dividends": [0.0]},
        index=pd.DatetimeIndex(["2026-03-02 00:00:00-05:00"], name="Date"))
    out = normalize(raw, "aapl")
    assert list(out.columns) == ["Date", "Symbol", "Open", "High", "Low", "Close", "Volume"]
    assert out["Date"].iloc[0] == pd.Timestamp("2026-03-02")
    assert out["Symbol"].iloc[0] == "AAPL"
