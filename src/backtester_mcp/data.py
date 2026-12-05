from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import duckdb

_OHLCV_ALIASES = {
    "open": ["open", "o"],
    "high": ["high", "h"],
    "low": ["low", "l"],
    "close": ["close", "c", "price", "adj close", "adj_close", "adjclose"],
    "volume": ["volume", "vol", "v"],
}

_DATE_ALIASES = ["date", "timestamp", "time", "datetime", "dt", "ts"]


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    col_lower = {c: c.strip().lower() for c in df.columns}
    df = df.rename(columns=col_lower)

    # find and set date index
    for alias in _DATE_ALIASES:
        if alias in df.columns:
            df[alias] = pd.to_datetime(df[alias])
            df = df.set_index(alias).sort_index()
            break

    # normalize OHLCV names
    rename = {}
    for canon, aliases in _OHLCV_ALIASES.items():
        if canon in df.columns:
            continue
        for alias in aliases:
            if alias in df.columns:
                rename[alias] = canon
                break
    if rename:
        df = df.rename(columns=rename)

    return df


def load(source: str) -> pd.DataFrame:
    """Load price data from CSV, Parquet, or DuckDB query."""
    source = source.strip()

    if source.upper().startswith("SELECT ") or source.upper().startswith("FROM "):
        return _load_duckdb(source)

    path = Path(source)
    if not path.exists():
        raise FileNotFoundError(f"data file not found: {source}")

    suffix = path.suffix.lower()
    if suffix == ".parquet":
        df = pd.read_parquet(path)
    elif suffix in (".csv", ".tsv"):
        df = pd.read_csv(path)
    else:
        raise ValueError(f"unsupported file format: {suffix}")

    return _normalize_columns(df)


def _load_duckdb(query: str) -> pd.DataFrame:
    con = duckdb.connect()
    df = con.execute(query).fetchdf()
    con.close()
    return _normalize_columns(df)


def to_arrays(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Extract available price/volume arrays from a normalized DataFrame."""
    out = {}
    for col in ["open", "high", "low", "close", "volume"]:
        if col in df.columns:
            out[col] = df[col].to_numpy(dtype=np.float64)
    return out


# conventions an estimate is snapped to when it lands within 5% of one
_ANNUALIZATION_CONVENTIONS = (
    1, 4, 12, 52, 252, 365, 252 * 6.5, 252 * 24, 365 * 24,
    252 * 390, 365 * 24 * 60,
)


def infer_periods_per_year(df: pd.DataFrame, default: float = 252.0) -> float:
    """Estimate bars per year from a DatetimeIndex, for annualizing metrics.

    Counts the bars actually observed per elapsed calendar year, which
    handles weekends and market hours without any calendar logic (a US
    equity daily series gives ~252, a 24/7 hourly crypto series ~8760).
    Estimates within 5% of a common convention are snapped to it. Falls back
    to ``default`` when the index is not datetime-like or spans no time.
    """
    idx = df.index
    if not isinstance(idx, pd.DatetimeIndex) or len(idx) < 3:
        return float(default)
    span_years = (idx.max() - idx.min()).total_seconds() / (365.25 * 86400)
    if span_years <= 0:
        return float(default)
    est = (len(idx) - 1) / span_years
    for conv in _ANNUALIZATION_CONVENTIONS:
        if abs(est - conv) / conv < 0.05:
            return float(conv)
    return float(round(est))
