import datetime as dt
import json

import numpy as np
import pandas as pd
import pytest

from stock_pipeline.quality import run_checks, write_report

TODAY = dt.date(2026, 6, 20)


def check(spark, df, **kwargs):
    kwargs.setdefault("today", TODAY)
    clean, quarantine, report = run_checks(spark.createDataFrame(df), **kwargs)
    return clean.toPandas(), quarantine.toPandas(), report


def test_clean_data_passes(spark, prices):
    clean, quarantine, report = check(spark, prices)
    assert report.passed
    assert report.clean_rows == len(prices) and len(quarantine) == 0
    assert report.duplicate_rows == 0
    assert set(report.rule_violations.values()) == {0}


def test_duplicate_dates_are_removed_and_counted(spark, prices):
    dupes = prices.iloc[[3, 50, 50]]
    clean, _, report = check(spark, pd.concat([prices, dupes]), max_bad_row_ratio=0.05)
    assert report.duplicate_rows == 3
    assert len(clean) == len(prices)
    assert not clean.duplicated(["Symbol", "Date"]).any()


@pytest.mark.parametrize("column,value,rule", [
    ("Close", np.nan, "missing_values"),
    ("Volume", None, "missing_values"),
    ("Low", -1.0, "non_positive_price"),
    ("High", 1.0, "high_below_open_close_low"),
    ("Low", 10_000.0, "low_above_open_close"),
])
def test_bad_rows_are_quarantined_with_reason(spark, prices, column, value, rule):
    df = prices.copy()
    if column == "Volume":
        df["Volume"] = df["Volume"].astype("Int64")
        df.loc[7, "Volume"] = pd.NA
    else:
        df.loc[7, column] = value
    clean, quarantine, report = check(spark, df, max_bad_row_ratio=0.05)
    assert report.passed
    assert report.rule_violations[rule] >= 1
    assert len(quarantine) == 1 and rule in quarantine["failed_rules"].iloc[0]
    assert len(clean) == len(prices) - 1


def test_run_fails_when_too_many_rows_are_bad(spark, prices):
    df = prices.copy()
    df.loc[:9, "Close"] = np.nan  # 10 of 240 rows = 4.2%
    _, _, report = check(spark, df, max_bad_row_ratio=0.01)
    assert not report.passed
    assert "exceeds limit" in report.failure_reason


def test_stale_symbols_are_flagged(spark, prices):
    # Synthetic data ends in mid-June 2026; checking a month later should flag both symbols.
    _, _, report = check(spark, prices, today=dt.date(2026, 7, 31))
    assert report.stale_symbols == ["AAPL", "MSFT"]
    assert report.passed  # staleness is a warning, not a failure


def test_empty_input_fails(spark, prices):
    empty = spark.createDataFrame(prices).limit(0)
    _, _, report = run_checks(empty, today=TODAY)
    assert not report.passed


def test_report_is_written_as_json(spark, prices, tmp_path):
    _, _, report = check(spark, prices)
    path = write_report(report, tmp_path, TODAY)
    assert json.loads(path.read_text())["clean_rows"] == len(prices)
