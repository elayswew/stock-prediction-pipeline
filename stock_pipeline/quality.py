"""Data-quality checks run in Spark before any feature is computed.

Row-level rule violations are written to a quarantine folder instead of being
silently dropped, duplicates are removed, and the run fails if the share of bad
rows crosses a threshold.
"""
import datetime as dt
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F

REQUIRED = ["Date", "Symbol", "Open", "High", "Low", "Close", "Volume"]
PRICES = ["Open", "High", "Low", "Close"]


class DataQualityError(RuntimeError):
    pass


@dataclass
class QualityReport:
    total_rows: int = 0
    duplicate_rows: int = 0
    rule_violations: dict = field(default_factory=dict)
    quarantined_rows: int = 0
    clean_rows: int = 0
    bad_row_ratio: float = 0.0
    latest_date_by_symbol: dict = field(default_factory=dict)
    stale_symbols: list = field(default_factory=list)
    passed: bool = True
    failure_reason: str = ""

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, default=str)


def row_rules():
    """Each rule is a boolean Column that is True when the row is valid."""
    not_null = F.lit(True)
    for c in REQUIRED:
        not_null = not_null & F.col(c).isNotNull()
    for c in PRICES:
        not_null = not_null & ~F.isnan(c)
    return {
        "missing_values": not_null,
        "non_positive_price": F.least(*[F.col(c) for c in PRICES]) > 0,
        "high_below_open_close_low": (F.col("High") >= F.greatest("Open", "Close", "Low")),
        "low_above_open_close": (F.col("Low") <= F.least("Open", "Close")),
        "negative_volume": F.col("Volume") >= 0,
    }


def run_checks(df: DataFrame, max_bad_row_ratio: float = 0.01, max_staleness_days: int = 5,
               today: dt.date | None = None):
    """Returns (clean_df, quarantine_df, report)."""
    today = today or dt.date.today()
    report = QualityReport(total_rows=df.count())
    if report.total_rows == 0:
        report.passed, report.failure_reason = False, "no rows to check"
        return df, df, report

    # 1) Duplicate (Symbol, Date) keys: keep one row, count the rest.
    w = Window.partitionBy("Symbol", "Date").orderBy(F.col("Volume").desc_nulls_last())
    ranked = df.withColumn("_rn", F.row_number().over(w))
    report.duplicate_rows = ranked.filter("_rn > 1").count()
    deduped = ranked.filter("_rn = 1").drop("_rn")

    # 2) Row-level rules, evaluated in one pass. A failed rule is recorded per row.
    rules = row_rules()
    failed = F.filter(
        F.array(*[F.when(~F.coalesce(cond, F.lit(False)), F.lit(name)) for name, cond in rules.items()]),
        lambda x: x.isNotNull(),
    )
    flagged = deduped.withColumn("failed_rules", failed).cache()

    counts = (flagged.select(F.explode("failed_rules").alias("rule"))
              .groupBy("rule").count().collect())
    report.rule_violations = {name: 0 for name in rules} | {r["rule"]: r["count"] for r in counts}

    quarantine = flagged.filter(F.size("failed_rules") > 0)
    clean = flagged.filter(F.size("failed_rules") == 0).drop("failed_rules")
    report.quarantined_rows = quarantine.count()
    report.clean_rows = clean.count()
    report.bad_row_ratio = round(
        (report.quarantined_rows + report.duplicate_rows) / report.total_rows, 6)

    # 3) Freshness per symbol (warning only: markets close on weekends and holidays).
    latest = clean.groupBy("Symbol").agg(F.max("Date").alias("latest")).collect()
    report.latest_date_by_symbol = {r["Symbol"]: r["latest"].date().isoformat() for r in latest}
    report.stale_symbols = sorted(
        s for s, d in report.latest_date_by_symbol.items()
        if (today - dt.date.fromisoformat(d)).days > max_staleness_days)

    if report.bad_row_ratio > max_bad_row_ratio:
        report.passed = False
        report.failure_reason = (f"bad row ratio {report.bad_row_ratio:.2%} "
                                 f"exceeds limit {max_bad_row_ratio:.2%}")
    elif report.clean_rows == 0:
        report.passed, report.failure_reason = False, "no clean rows left"

    return clean, quarantine, report


def write_report(report: QualityReport, reports_dir: Path, run_date: dt.date) -> Path:
    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    path = reports_dir / f"quality_{run_date.isoformat()}.json"
    path.write_text(report.to_json())
    return path
