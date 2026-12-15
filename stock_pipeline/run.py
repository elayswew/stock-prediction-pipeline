"""Pipeline entry point. Each stage can run alone (one Airflow task per stage) or all in order.

    python -m stock_pipeline.run all
    python -m stock_pipeline.run ingest --symbols AAPL MSFT
"""
import argparse
import datetime as dt
import json
import logging
import sys
from pathlib import Path

from .config import PipelineConfig

log = logging.getLogger("stock_pipeline")


def stage_ingest(cfg: PipelineConfig) -> dict:
    from .ingest import ingest

    result = ingest(cfg.symbols, cfg.raw_dir, cfg.history_period)
    if not result["ok"]:
        raise RuntimeError(f"every symbol failed to ingest: {result['failed']}")
    return result


def stage_quality(cfg: PipelineConfig, run_date: dt.date) -> dict:
    from .quality import DataQualityError, run_checks, write_report
    from .spark import get_spark

    spark = get_spark()
    raw = spark.read.parquet(str(cfg.raw_dir))
    clean, quarantine, report = run_checks(raw, cfg.max_bad_row_ratio, cfg.max_staleness_days, run_date)
    path = write_report(report, cfg.reports_dir, run_date)
    log.info("quality report written to %s", path)
    if report.quarantined_rows:
        quarantine.write.mode("overwrite").parquet(str(cfg.quarantine_dir / run_date.isoformat()))
    if not report.passed:
        raise DataQualityError(report.failure_reason)
    clean.write.mode("overwrite").partitionBy("Symbol").parquet(str(cfg.data_dir / "validated"))
    return json.loads(report.to_json())


def stage_features(cfg: PipelineConfig) -> int:
    from .spark import get_spark
    from .transform import add_features, write_features

    spark = get_spark()
    validated = spark.read.parquet(str(cfg.data_dir / "validated"))
    features = add_features(validated)
    write_features(features, cfg.curated_dir)
    n = spark.read.parquet(str(cfg.curated_dir)).count()
    log.info("wrote %d feature rows to %s", n, cfg.curated_dir)
    return n


def stage_train(cfg: PipelineConfig, run_date: dt.date) -> list:
    import pandas as pd

    from model import select_best_model
    from .transform import FEATURE_COLUMNS

    df = pd.read_parquet(cfg.curated_dir)
    df["Symbol"] = df["Symbol"].astype(str)
    rows = []
    for symbol, g in df.sort_values("Date").groupby("Symbol"):
        train = g.dropna(subset=["target_high", "target_low"])
        latest = g[FEATURE_COLUMNS].iloc[[-1]]
        out = {"symbol": symbol, "as_of": str(g["Date"].iloc[-1].date()),
               "last_close": round(float(g["Close"].iloc[-1]), 2)}
        for target in ("high", "low"):
            name, model, scores = select_best_model(train[FEATURE_COLUMNS], train[f"target_{target}"])
            out[f"pred_{target}"] = round(float(model.predict(latest)[0]), 2)
            out[f"{target}_model"] = name
            out[f"{target}_cv_mae"] = round(scores[name], 3)
        rows.append(out)
    path = cfg.reports_dir / f"predictions_{run_date.isoformat()}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
    log.info("predictions written to %s", path)
    return rows


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=["ingest", "quality", "features", "train", "all"])
    parser.add_argument("--symbols", nargs="+")
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--run-date", type=dt.date.fromisoformat, default=dt.date.today())
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    kwargs = {}
    if args.symbols:
        kwargs["symbols"] = [s.upper() for s in args.symbols]
    if args.data_dir:
        kwargs["data_dir"] = args.data_dir
    cfg = PipelineConfig(**kwargs)

    stages = ["ingest", "quality", "features", "train"] if args.stage == "all" else [args.stage]
    exit_code = 0
    for stage in stages:
        log.info("=== stage: %s ===", stage)
        if stage == "ingest":
            result = stage_ingest(cfg)
            if result["failed"]:
                exit_code = 1  # finish the run with the symbols that worked, but report failure
        elif stage == "quality":
            stage_quality(cfg, args.run_date)
        elif stage == "features":
            stage_features(cfg)
        elif stage == "train":
            stage_train(cfg, args.run_date)
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
