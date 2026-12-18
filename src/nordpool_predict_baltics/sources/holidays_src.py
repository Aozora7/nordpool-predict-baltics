"""Offline Baltic public holiday indicator generator."""

from zoneinfo import ZoneInfo

import holidays
import pandas as pd

from nordpool_predict_baltics.config import ZONE_TIMEZONES, ZONES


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
