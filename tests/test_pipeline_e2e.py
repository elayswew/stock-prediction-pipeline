"""Run every stage end to end on synthetic data, with the yfinance call stubbed out."""
import datetime as dt

import pandas as pd

from stock_pipeline import ingest as ingest_mod
from stock_pipeline import run
from tests.conftest import make_prices


def test_full_pipeline(spark, tmp_path, monkeypatch):
    seeds = {"AAPL": 1, "MSFT": 2}
    monkeypatch.setattr(ingest_mod, "fetch_prices",
                        lambda s, period="5y": make_prices(s, n=200, seed=seeds[s]))
    # ingest() binds fetch_prices as a default argument at import time, so patch the default too.
    monkeypatch.setattr(ingest_mod.ingest, "__defaults__", ("5y", ingest_mod.fetch_prices))

    code = run.main(["all", "--symbols", "AAPL", "MSFT", "--data-dir", str(tmp_path),
                     "--run-date", "2026-10-09"])
    assert code == 0

    assert (tmp_path / "reports" / "quality_2026-10-09.json").exists()
    features = pd.read_parquet(tmp_path / "curated" / "features")
    assert features["Symbol"].astype(str).value_counts().to_dict() == {"AAPL": 181, "MSFT": 181}
    preds = pd.read_csv(tmp_path / "reports" / "predictions_2026-10-09.csv")
    assert list(preds["symbol"]) == ["AAPL", "MSFT"]
    assert (preds["pred_high"] >= preds["pred_low"]).all()
