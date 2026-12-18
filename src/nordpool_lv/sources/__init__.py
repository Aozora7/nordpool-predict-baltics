"""Data source modules for Baltic electricity price prediction."""

import pandas as pd


def ensure_utc_timestamp(value: str | pd.Timestamp) -> pd.Timestamp:
    """Convert a timestamp or ISO string to a UTC-aware pandas Timestamp."""
    ts = pd.Timestamp(value)
    return ts.tz_convert("UTC") if ts.tzinfo else ts.tz_localize("UTC")


def to_utc_hourly_ns(values: pd.Series | pd.DatetimeIndex) -> pd.Series | pd.DatetimeIndex:
    """Normalize timestamps to UTC hourly resolution at nanosecond precision."""
    dt = pd.to_datetime(values, utc=True)
    if isinstance(dt, pd.DatetimeIndex):
        return dt.floor("h").as_unit("ns")
    return dt.dt.floor("h").dt.as_unit("ns")
