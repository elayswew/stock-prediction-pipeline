"""Technical features computed with Spark window functions, partitioned by symbol.

Mirrors the original pandas logic in features.py (tests check the two agree).
A rolling statistic is null until its window holds n non-null values, matching
pandas' rolling(n) semantics.
"""
from pyspark.sql import Column, DataFrame, Window
from pyspark.sql import functions as F

FEATURE_COLUMNS = [
    "ma_5", "ma_10", "ma_20",
    "daily_return", "volatility_10",
    "range_position", "volume_change",
    "momentum_10", "rsi_14",
]
TARGET_COLUMNS = ["target_high", "target_low"]


def by_symbol():
    # Built lazily: a Window needs an active SparkSession.
    return Window.partitionBy("Symbol").orderBy("Date")


def _rolling(col: str, n: int, agg, forward: bool = False) -> Column:
    w = by_symbol().rowsBetween(0, n - 1) if forward else by_symbol().rowsBetween(-(n - 1), 0)
    return F.when(F.count(col).over(w) == n, agg(col).over(w))


def _safe_div(num: Column, den: Column) -> Column:
    return F.when(den != 0, num / den)


def add_features(df: DataFrame) -> DataFrame:
    df = (
        df.withColumn("ma_5", _rolling("Close", 5, F.avg))
        .withColumn("ma_10", _rolling("Close", 10, F.avg))
        .withColumn("ma_20", _rolling("Close", 20, F.avg))
        .withColumn("daily_return", _safe_div(F.col("Close"), F.lag("Close", 1).over(by_symbol())) - 1)
        .withColumn("_high_5", _rolling("High", 5, F.max))
        .withColumn("_low_5", _rolling("Low", 5, F.min))
        .withColumn("_vol_ma_5", _rolling("Volume", 5, F.avg))
        .withColumn("momentum_10", _safe_div(F.col("Close"), F.lag("Close", 10).over(by_symbol())) - 1)
        .withColumn("_delta", F.col("Close") - F.lag("Close", 1).over(by_symbol()))
    )
    df = (
        df.withColumn("volatility_10", _rolling("daily_return", 10, F.stddev_samp))
        .withColumn("range_position",
                    _safe_div(F.col("Close") - F.col("_low_5"), F.col("_high_5") - F.col("_low_5")))
        .withColumn("volume_change", _safe_div(F.col("Volume"), F.col("_vol_ma_5")))
        .withColumn("_gain", F.greatest(F.col("_delta"), F.lit(0.0)))
        .withColumn("_loss", F.greatest(-F.col("_delta"), F.lit(0.0)))
    )
    df = (
        df.withColumn("_avg_gain", _rolling("_gain", 14, F.avg))
        .withColumn("_avg_loss", _rolling("_loss", 14, F.avg))
        .withColumn("rsi_14",
                    F.when(F.col("_avg_loss") == 0, F.when(F.col("_avg_gain").isNotNull(), F.lit(100.0)))
                    .otherwise(100 - 100 / (1 + F.col("_avg_gain") / F.col("_avg_loss"))))
        # Targets look forward: highest high / lowest low over the next 5 trading days.
        .withColumn("target_high", _rolling("High", 5, F.max, forward=True))
        .withColumn("target_low", _rolling("Low", 5, F.min, forward=True))
    )
    df = df.drop(*[c for c in df.columns if c.startswith("_")])
    # Drop warm-up rows that lack features; keep rows that lack targets (the latest days
    # are exactly what we predict on).
    return df.dropna(subset=FEATURE_COLUMNS)


def write_features(df: DataFrame, out_dir) -> None:
    (df.repartition("Symbol")
       .write.mode("overwrite")
       .partitionBy("Symbol")
       .parquet(str(out_dir)))
