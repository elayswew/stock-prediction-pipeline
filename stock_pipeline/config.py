import os
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_SYMBOLS = ["AAPL", "MSFT", "NVDA", "MU", "V"]


@dataclass(frozen=True)
class PipelineConfig:
    symbols: list = field(default_factory=lambda: list(DEFAULT_SYMBOLS))
    data_dir: Path = Path(os.environ.get("PIPELINE_DATA_DIR", "data"))
    history_period: str = "5y"
    # Fail the run if more than this share of rows breaks a quality rule.
    max_bad_row_ratio: float = 0.01
    # Warn if the newest row is older than this many calendar days.
    max_staleness_days: int = 5

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def curated_dir(self) -> Path:
        return self.data_dir / "curated" / "features"

    @property
    def quarantine_dir(self) -> Path:
        return self.data_dir / "quarantine"

    @property
    def reports_dir(self) -> Path:
        return self.data_dir / "reports"
