import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@pytest.fixture(scope="session")
def spark():
    from stock_pipeline.spark import get_spark

    session = get_spark("stock-pipeline-tests")
    yield session
    session.stop()


def make_prices(symbol: str, n: int = 120, seed: int = 0, start="2026-01-02") -> pd.DataFrame:
    """Synthetic random-walk OHLCV data that satisfies every quality rule."""
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, n)))
    open_ = close * (1 + rng.normal(0, 0.005, n))
    high = np.maximum(open_, close) * (1 + rng.uniform(0, 0.01, n))
    low = np.minimum(open_, close) * (1 - rng.uniform(0, 0.01, n))
    return pd.DataFrame({
        "Date": pd.bdate_range(start, periods=n),
        "Symbol": symbol,
        "Open": open_, "High": high, "Low": low, "Close": close,
        "Volume": rng.integers(1_000_000, 5_000_000, n).astype("int64"),
    })


@pytest.fixture
def prices():
    return pd.concat([make_prices("AAPL", seed=1), make_prices("MSFT", seed=2)], ignore_index=True)
