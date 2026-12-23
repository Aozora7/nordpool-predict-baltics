"""Offline Baltic public holiday indicator generator."""

from collections.abc import Iterable
from datetime import date
from zoneinfo import ZoneInfo

import holidays
import pandas as pd

from nordpool_predict_baltics.config import ZONE_TIMEZONES, ZONES


def get_zone_holidays(zone: str, local_dates: Iterable[date]) -> dict[str, str]:
    """Return sorted {YYYY-MM-DD: holiday_name} map for local_dates in zone."""
    unique_dates = sorted({d for d in local_dates if d is not None})
    if not unique_dates:
        return {}

    years = sorted({d.year for d in unique_dates})
    cal = holidays.country_holidays(zone.upper(), years=years)
    return {d.isoformat(): str(cal[d]) for d in unique_dates if d in cal}


def add_holidays(df: pd.DataFrame, *, zones: tuple[str, ...] = ZONES) -> pd.DataFrame:
    """Add integer 0/1 holiday columns (holiday_lv, holiday_ee, holiday_lt) using local dates."""
    if df.empty:
        out = df.copy()
        for zone in zones:
            out[f"holiday_{zone}"] = pd.Series(dtype="int64")
        return out

    out = df.copy()
    ts_utc = pd.to_datetime(out["timestamp"], utc=True)

    for zone in zones:
        tz = ZoneInfo(ZONE_TIMEZONES[zone])
        local_dates = ts_utc.dt.tz_convert(tz).dt.date
        years = sorted({d.year for d in local_dates})
        cal = holidays.country_holidays(zone.upper(), years=years)
        out[f"holiday_{zone}"] = local_dates.map(lambda d: 1 if d in cal else 0).astype("int64")

    return out
