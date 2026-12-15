import numpy as np
import pandas as pd

import features as pandas_features
from stock_pipeline.transform import FEATURE_COLUMNS, TARGET_COLUMNS, add_features


def spark_features(spark, df):
    out = add_features(spark.createDataFrame(df)).toPandas()
    return out.sort_values(["Symbol", "Date"]).reset_index(drop=True)


def test_spark_features_match_original_pandas_logic(spark, prices):
    got = spark_features(spark, prices)
    expected = pd.concat(
        [pandas_features.add_features(g) for _, g in prices.groupby("Symbol")], ignore_index=True
    ).sort_values(["Symbol", "Date"]).reset_index(drop=True)

    assert len(got) == len(expected)
    for col in FEATURE_COLUMNS + TARGET_COLUMNS:
        np.testing.assert_allclose(got[col].to_numpy(float), expected[col].to_numpy(float),
                                   rtol=1e-9, equal_nan=True, err_msg=col)


def test_windows_do_not_leak_across_symbols(spark, prices):
    # AAPL alone must produce the same features as AAPL computed next to MSFT.
    alone = spark_features(spark, prices[prices.Symbol == "AAPL"])
    mixed = spark_features(spark, prices)
    mixed = mixed[mixed.Symbol == "AAPL"].reset_index(drop=True)
    pd.testing.assert_frame_equal(alone[FEATURE_COLUMNS], mixed[FEATURE_COLUMNS])


def test_warmup_rows_dropped_and_latest_rows_kept(spark, prices):
    got = spark_features(spark, prices)
    per_symbol = got.groupby("Symbol")
    # ma_20 needs 20 rows; the first 19 days per symbol have no features.
    assert (per_symbol.size() == 120 - 19).all()
    assert got[FEATURE_COLUMNS].notna().all().all()
    # The last 4 days per symbol have no complete 5-day future window, but are kept for prediction.
    assert (per_symbol["target_high"].apply(lambda s: s.isna().sum()) == 4).all()


def test_flat_prices_do_not_divide_by_zero(spark):
    from tests.conftest import make_prices

    df = make_prices("FLAT", n=40)
    for c in ["Open", "High", "Low", "Close"]:
        df[c] = 50.0
    got = spark_features(spark, df)
    assert (got["daily_return"] == 0).all()
    assert (got["rsi_14"] == 100).all()  # no losses -> RSI 100, same as pandas
    assert got["range_position"].isna().all()  # high == low over the window: undefined
