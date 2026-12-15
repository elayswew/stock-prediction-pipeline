# 📈 Stock Price Data Pipeline (PySpark + Airflow)

An end-to-end machine learning pipeline that predicts a stock's **next-week high and low**
from historical price data — covering data ingestion, feature engineering, model selection,
and evaluation.

## Overview

A daily batch pipeline that pulls five years of OHLCV prices for a list of symbols,
checks the data before using it, computes technical features with **PySpark**, and predicts
each stock's high/low range for the next 5 trading days. It runs every weekday on a
schedule (**GitHub Actions**, with an equivalent **Airflow** DAG) and is covered by **pytest**.

> **Note on scope:** This project demonstrates an end-to-end data/ML engineering workflow.
> It is **not** intended as a trading tool — short-term stock prices are close to a random
> walk and not reliably predictable. The value is in the methodology: data pipelines,
> data-quality checks, leakage-free validation, and honest evaluation.

## Architecture

```
 yfinance API
     │  ingest (retry with exponential backoff, one symbol at a time)
     ▼
 data/raw/Symbol=XXX/          raw Parquet, overwritten per symbol (idempotent reruns)
     │  quality checks (Spark)
     ├──────────────► data/quarantine/<date>/   rows that broke a rule, with the reason
     ├──────────────► data/reports/quality_<date>.json
     ▼
 data/validated/               deduplicated, rule-passing rows
     │  feature engineering (Spark window functions, partitioned by symbol)
     ▼
 data/curated/features/        Parquet partitioned by Symbol
     │  model selection (scikit-learn, time-series CV)
     ▼
 data/reports/predictions_<date>.csv
```

## Tech Stack

`Python` · `PySpark` · `Parquet` · `Airflow` · `GitHub Actions` · `pytest` · `scikit-learn` · `pandas` · `yfinance`

## How to Run

Requires Python 3.10+ and Java 17+ (for Spark).

```bash
pip install -r requirements-dev.txt

python -m stock_pipeline.run all                         # every stage, default symbols
python -m stock_pipeline.run all --symbols AAPL MSFT V   # pick symbols
python -m stock_pipeline.run quality                     # or run one stage at a time
pytest -v
```

## Project Structure

| Path | Purpose |
|------|---------|
| `stock_pipeline/ingest.py` | Fetch prices from yfinance with retries; write raw Parquet per symbol |
| `stock_pipeline/quality.py` | Spark data-quality checks, quarantine, JSON report |
| `stock_pipeline/transform.py` | Spark window-function features and prediction targets |
| `stock_pipeline/run.py` | CLI that runs one stage or all of them |
| `dags/stock_pipeline_dag.py` | Airflow DAG: one task per stage, 3 retries with exponential backoff |
| `.github/workflows/daily_pipeline.yml` | Runs the pipeline every weekday at 22:30 UTC |
| `.github/workflows/ci.yml` | Runs the test suite on every push and pull request |
| `model.py` | Model comparison and selection (used by the `train` stage) |
| `features.py`, `data_loader.py` | Original pandas + SQLite version, kept as the reference the Spark features are tested against |
| `tests/` | pytest suite (see below) |

## Data-Quality Checks

Run in Spark before any feature is computed. Each run writes a JSON report.

| Check | What happens |
|-------|--------------|
| Duplicate `(Symbol, Date)` rows | Extra copies are dropped and counted |
| Missing values in any OHLCV column | Row moved to quarantine |
| Price ≤ 0 | Row moved to quarantine |
| `High` below Open/Close/Low, or `Low` above Open/Close | Row moved to quarantine |
| Negative volume | Row moved to quarantine |
| Bad rows > 1% of the batch | **Run fails** so bad data never reaches the features |
| Newest date older than 5 days | Symbol listed as stale (warning only, since markets close on weekends and holidays) |

Quarantined rows keep a `failed_rules` column so it's clear why each one was rejected.

## Scheduling and Failure Handling

- **GitHub Actions** runs `python -m stock_pipeline.run all` every weekday after the US close
  and posts the quality report and predictions to the job summary. Outputs are kept as
  build artifacts for 30 days.
- **Airflow DAG** (`dags/stock_pipeline_dag.py`) runs the same four stages as separate tasks
  (`ingest → quality_checks → spark_features → train_and_predict`), each with 3 retries and
  exponential backoff, so a failure is retried from the stage that failed.
- **Retries at the API call.** yfinance calls retry up to 3 times with exponential backoff.
  yfinance returns an empty frame instead of raising on some failures, so an empty result
  counts as a failure too.
- **Symbol isolation.** One symbol failing doesn't stop the others; the run finishes with
  the rest and then exits non-zero so the failure is visible.

## Tests

`pytest` covers:

- **Spark vs. pandas parity:** the Spark features match the original pandas implementation
  to 1e-9 on synthetic data, including warm-up rows and forward-looking targets.
- **No leakage between symbols:** features for one stock are identical whether computed
  alone or alongside others.
- **Each quality rule:** a bad row of each kind is quarantined with the right reason;
  duplicates are removed; the run fails above the bad-row threshold; empty input fails.
- **Retries and idempotency:** backoff timing, giving up after the last attempt, one bad
  symbol not blocking the rest, reruns not duplicating rows.
- **End to end:** every stage on synthetic data with the API stubbed out.
- **Airflow DAG** parses with the expected task order and retries (runs when Airflow is installed).

## Key Design Decisions

- **Time-series cross-validation, not random splits.** Stock data is ordered in time, so
  training folds always precede test folds. Random splits would leak future information into
  training (lookahead bias), inflating performance unrealistically.

- **Separated feature and target NaN handling.** Features need past data (NaN at the start
  from rolling windows); targets need future data (NaN at the end, since the future hasn't
  happened). Training drops rows without targets, but **prediction keeps the latest rows** —
  because prediction doesn't need a label, and those most recent days are exactly what we
  want to forecast.

- **Idempotent, per-symbol storage.** Re-running shouldn't create duplicate rows, but the
  store should still hold multiple stocks. Each symbol has its own raw Parquet partition,
  and a rerun overwrites only that partition. (The original SQLite version did the same
  with a parameterized delete-then-insert per symbol.)

- **Quarantine instead of silently dropping.** Bad rows are kept with the rule they broke,
  so a data problem can be traced to its source rather than disappearing.

- **Window functions partitioned by symbol.** Rolling statistics are computed per symbol
  in one pass over all stocks, and a rolling value stays null until its window is full,
  matching pandas' `rolling(n)` behavior.

- **Empirical model selection over assumptions.** Rather than assuming a complex model wins,
  I let cross-validation decide.

## Results & Findings

A notable finding: **simple linear models (Linear Regression, Ridge) clearly outperformed
the tree-based ensembles (Random Forest, Gradient Boosting)** — several times lower error
(roughly 3x–7x depending on the stock). On noisy financial data, the more flexible models
overfit the noise, while the simpler models generalized better.

Tree-based models also **cannot extrapolate beyond the value range seen in training**: a
stock making new highs pushes test-period prices above anything in the training window, so
the trees systematically underestimate. This effect is larger for high-priced, trending
stocks (e.g. MU) than for more moderate ones (e.g. AAPL), which is why the gap between
linear and tree models varies by stock. A concrete reminder that more complex isn't always
better.

## Limitations

- **Short-term prices are near-random.** A low MAE here doesn't imply real predictive power;
  a naive "tomorrow ≈ today" baseline achieves comparable error because prices move little
  day-to-day. This pipeline is a methodology demonstration, not a trading signal.
- **Price-only features.** The model uses only historical prices, ignoring fundamentals,
  news, and macro factors that drive real markets.
- **Tree models extrapolate poorly (in fact, not at all).** For a stock at all-time highs,
  they cannot predict beyond the highest value seen in training, leading to large errors.

## Future Work

- Add a **naive baseline** for honest benchmarking (does the model actually beat "tomorrow ≈ today"?)
- Add **XGBoost / LightGBM** as stronger ensemble options
- Add **cross-asset features** (correlated stocks or a sector index), since related stocks move together
- Backtest predicted ranges against actuals over time

---

*Originally built in 2023 with pandas and SQLite; rebuilt in 2026 with PySpark, data-quality checks, scheduling and tests.*
