"""Out-of-sample live prediction archive and multi-horizon history exporter."""

import json
import logging
from datetime import date
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error

from nordpool_predict_baltics.backtest import _clean_float, _compute_zone_metrics, _ts_to_ms
from nordpool_predict_baltics.config import ZONE_TIMEZONES
from nordpool_predict_baltics.sources import ensure_utc_timestamp, to_utc_hourly_ns
from nordpool_predict_baltics.sources.holidays_src import get_zone_holidays

logger = logging.getLogger(__name__)

ARCHIVE_COLUMNS: tuple[str, ...] = (
    "issued_at",
    "zone",
    "target_timestamp",
    "predicted_ckwh",
    "predicted_unscaled_ckwh",
    "spike_risk",
    "volatile_likelihood",
    "baltic_wind_mw",
    "hydro_lv_mw",
)
DEFAULT_ARCHIVE_RETENTION_DAYS = 365
DEFAULT_HISTORY_EXPORT_DAYS = 30

HORIZON_SPECS: dict[str, dict[str, Any]] = {
    "1d": {"label": "1 day ahead", "target_hours": 24, "min_hours": 12, "max_hours": 42},
    "3d": {"label": "3 days ahead", "target_hours": 72, "min_hours": 54, "max_hours": 90},
    "7d": {"label": "7 days ahead", "target_hours": 168, "min_hours": 144, "max_hours": 192},
}

_FLOAT_COLS = (
    "predicted_ckwh",
    "predicted_unscaled_ckwh",
    "volatile_likelihood",
    "baltic_wind_mw",
    "hydro_lv_mw",
)


def _to_utc_ns(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, utc=True).astype("datetime64[ns, UTC]")


def empty_archive() -> pd.DataFrame:
    """Return an empty prediction archive DataFrame with canonical column dtypes."""
    return pd.DataFrame(
        {
            "issued_at": pd.Series(dtype="datetime64[ns, UTC]"),
            "zone": pd.Series(dtype="object"),
            "target_timestamp": pd.Series(dtype="datetime64[ns, UTC]"),
            "predicted_ckwh": pd.Series(dtype="float64"),
            "predicted_unscaled_ckwh": pd.Series(dtype="float64"),
            "spike_risk": pd.Series(dtype="bool"),
            "volatile_likelihood": pd.Series(dtype="float64"),
            "baltic_wind_mw": pd.Series(dtype="float64"),
            "hydro_lv_mw": pd.Series(dtype="float64"),
        }
    )


def _normalize_archive(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return empty_archive()

    out = df.copy()
    for col in ARCHIVE_COLUMNS:
        if col not in out.columns:
            if col == "spike_risk":
                out[col] = False
            elif col in ("issued_at", "target_timestamp"):
                out[col] = pd.NaT
            elif col == "zone":
                out[col] = ""
            else:
                out[col] = np.nan

    out = out[list(ARCHIVE_COLUMNS)].copy()
    out["issued_at"] = _to_utc_ns(out["issued_at"])
    out["target_timestamp"] = _to_utc_ns(out["target_timestamp"])
    out["zone"] = out["zone"].astype(str).str.lower()
    out["spike_risk"] = out["spike_risk"].fillna(False).astype(bool)
    for col in _FLOAT_COLS:
        out[col] = pd.to_numeric(out[col], errors="coerce").astype("float64")
    return out


def load_prediction_archive(path: str | Path) -> pd.DataFrame:
    """Load prediction archive from Parquet, returning an empty archive if missing."""
    arch_path = Path(path)
    if not arch_path.exists():
        return empty_archive()

    df = _normalize_archive(pd.read_parquet(arch_path))
    return (
        df.sort_values(["zone", "target_timestamp", "issued_at"])
        .drop_duplicates(subset=["issued_at", "zone", "target_timestamp"], keep="last")
        .reset_index(drop=True)
    )


def save_prediction_archive(df: pd.DataFrame, path: str | Path) -> Path:
    """Persist prediction archive to Parquet with Snappy compression."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    clean = _normalize_archive(df)
    if not clean.empty:
        clean = (
            clean.sort_values(["zone", "target_timestamp", "issued_at"])
            .drop_duplicates(subset=["issued_at", "zone", "target_timestamp"], keep="last")
            .reset_index(drop=True)
        )
    clean.to_parquet(out_path, index=False, compression="snappy")
    logger.info("Saved %d archive rows to %s", len(clean), out_path)
    return out_path


def extract_out_of_sample_predictions(
    df_window: pd.DataFrame,
    zone: str,
    issued_at_utc: pd.Timestamp | str,
) -> pd.DataFrame:
    """Extract strictly out-of-sample future predictions not yet backed by published prices."""
    if df_window.empty or "timestamp" not in df_window.columns:
        return empty_archive()

    issued_ts = ensure_utc_timestamp(issued_at_utc).floor("s")
    future_cutoff = issued_ts.ceil("h")
    target_ts = to_utc_hourly_ns(df_window["timestamp"])

    mask = target_ts >= future_cutoff
    if "predicted_ckwh" in df_window.columns:
        mask &= df_window["predicted_ckwh"].notna()
    else:
        return empty_archive()

    price_col = f"price_{zone.lower()}"
    if price_col in df_window.columns:
        mask &= df_window[price_col].isna()

    filtered = df_window.loc[mask].copy()
    if filtered.empty:
        return empty_archive()

    filtered_ts = to_utc_hourly_ns(filtered["timestamp"])
    n_rows = len(filtered)

    def _opt_series(col: str) -> pd.Series:
        if col in filtered.columns:
            return pd.to_numeric(filtered[col], errors="coerce").astype("float64")
        return pd.Series(np.nan, index=filtered.index, dtype="float64")

    spike_series = (
        filtered["spike_risk"].fillna(False).astype(bool)
        if "spike_risk" in filtered.columns
        else pd.Series(False, index=filtered.index, dtype="bool")
    )

    out = pd.DataFrame(
        {
            "issued_at": pd.Series([issued_ts] * n_rows, dtype="datetime64[ns, UTC]"),
            "zone": [zone.lower()] * n_rows,
            "target_timestamp": filtered_ts.to_numpy(),
            "predicted_ckwh": _opt_series("predicted_ckwh").to_numpy(),
            "predicted_unscaled_ckwh": _opt_series("predicted_unscaled_ckwh").to_numpy(),
            "spike_risk": spike_series.to_numpy(),
            "volatile_likelihood": _opt_series("volatile_likelihood").to_numpy(),
            "baltic_wind_mw": _opt_series("baltic_wind_mw").to_numpy(),
            "hydro_lv_mw": _opt_series("hydro_lv_mw").to_numpy(),
        }
    )
    return _normalize_archive(out)


def append_predictions_to_archive(
    archive_df: pd.DataFrame,
    new_rows: pd.DataFrame,
    *,
    retention_days: int = DEFAULT_ARCHIVE_RETENTION_DAYS,
    now_utc: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Append new out-of-sample rows, deduplicate, and prune rows older than retention_days."""
    if retention_days < 1:
        raise ValueError("retention_days must be >= 1")

    base = _normalize_archive(archive_df)
    incoming = _normalize_archive(new_rows)

    if base.empty and incoming.empty:
        return empty_archive()
    if base.empty:
        combined = incoming
    elif incoming.empty:
        combined = base
    else:
        combined = pd.concat([base, incoming], ignore_index=True)

    now_ts = ensure_utc_timestamp(now_utc) if now_utc is not None else ensure_utc_timestamp(
        pd.Timestamp.now("UTC")
    )
    cutoff_ts = now_ts - pd.Timedelta(days=retention_days)
    combined = combined.loc[combined["issued_at"] >= cutoff_ts].copy()
    if combined.empty:
        return empty_archive()

    return (
        combined.sort_values(["zone", "target_timestamp", "issued_at"])
        .drop_duplicates(subset=["issued_at", "zone", "target_timestamp"], keep="last")
        .reset_index(drop=True)
    )


def _empty_horizon_metrics() -> dict[str, Any]:
    return {
        "evaluated_hours": 0,
        "spike_hours": 0,
        "mae_ckwh": None,
        "rmse_ckwh": None,
        "bias_ckwh": None,
        "r2": None,
        "pearson_r": None,
        "unscaled_mae_ckwh": None,
        "unscaled_rmse_ckwh": None,
        "daily_avg_mae_ckwh": None,
        "avg_lead_hours": None,
    }


def build_zone_history_report(
    archive_df: pd.DataFrame,
    df_actuals: pd.DataFrame,
    zone: str,
    *,
    generated_at: str,
    now_utc: pd.Timestamp | str,
    history_days: int = DEFAULT_HISTORY_EXPORT_DAYS,
    horizons: dict[str, dict[str, Any]] = HORIZON_SPECS,
) -> dict[str, Any]:
    """Build multi-horizon comparison report of archived predictions vs actual spot prices."""
    if history_days < 1:
        raise ValueError("history_days must be >= 1")

    z_lower = zone.lower()
    tz_name = ZONE_TIMEZONES[z_lower]
    tz = ZoneInfo(tz_name)
    now_ts = ensure_utc_timestamp(now_utc)

    arch = _normalize_archive(archive_df)
    zone_arch = arch.loc[arch["zone"] == z_lower].copy()

    if zone_arch.empty:
        archive_summary: dict[str, Any] = {
            "total_runs": 0,
            "first_issued_at": None,
            "latest_issued_at": None,
        }
    else:
        issued_unique = zone_arch["issued_at"].dropna().sort_values()
        archive_summary = {
            "total_runs": int(issued_unique.nunique()),
            "first_issued_at": issued_unique.iloc[0].strftime("%Y-%m-%dT%H:%M:%SZ"),
            "latest_issued_at": issued_unique.iloc[-1].strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        zone_arch["lead_hours"] = (
            zone_arch["target_timestamp"] - zone_arch["issued_at"]
        ) / pd.Timedelta(hours=1)

    price_col = f"price_{z_lower}"
    if (
        not df_actuals.empty
        and "timestamp" in df_actuals.columns
        and price_col in df_actuals.columns
    ):
        actuals = df_actuals[["timestamp", price_col]].copy()
        actuals["timestamp"] = to_utc_hourly_ns(actuals["timestamp"])
        actuals = actuals.rename(columns={price_col: "actual_ckwh"})
        actuals["actual_ckwh"] = pd.to_numeric(actuals["actual_ckwh"], errors="coerce")
        actuals = (
            actuals.dropna(subset=["actual_ckwh"])
            .sort_values("timestamp")
            .drop_duplicates(subset=["timestamp"], keep="last")
            .reset_index(drop=True)
        )
    else:
        actuals = pd.DataFrame(
            {
                "timestamp": pd.Series(dtype="datetime64[ns, UTC]"),
                "actual_ckwh": pd.Series(dtype="float64"),
            }
        )

    max_actual_ts = (
        actuals["timestamp"].max() if not actuals.empty else now_ts.floor("h")
    )
    window_start = max_actual_ts - pd.Timedelta(days=history_days)

    horizons_out: dict[str, Any] = {}
    seen_local_dates: set[date] = set()
    for h_key, spec in horizons.items():
        min_h = float(spec["min_hours"])
        max_h = float(spec["max_hours"])
        target_h = float(spec["target_hours"])

        base_entry: dict[str, Any] = {
            "label": str(spec["label"]),
            "target_hours": int(target_h),
            "min_hours": int(min_h),
            "max_hours": int(max_h),
        }

        if zone_arch.empty or actuals.empty:
            horizons_out[h_key] = {
                **base_entry,
                "metrics": _empty_horizon_metrics(),
                "daily": [],
                "hourly": [],
            }
            continue

        cand = zone_arch.loc[
            (zone_arch["lead_hours"] >= min_h) & (zone_arch["lead_hours"] <= max_h)
        ].copy()
        cand = cand.loc[
            (cand["target_timestamp"] >= window_start)
            & (cand["target_timestamp"] <= max_actual_ts)
        ].copy()

        if cand.empty:
            horizons_out[h_key] = {
                **base_entry,
                "metrics": _empty_horizon_metrics(),
                "daily": [],
                "hourly": [],
            }
            continue

        cand["_lead_dist"] = (cand["lead_hours"] - target_h).abs()
        best = (
            cand.sort_values(
                ["target_timestamp", "_lead_dist", "issued_at"],
                ascending=[True, True, False],
            )
            .drop_duplicates(subset=["target_timestamp"], keep="first")
            .rename(columns={"target_timestamp": "timestamp"})
            .drop(columns=["_lead_dist"])
        )

        matched = pd.merge(best, actuals, on="timestamp", how="inner")
        matched = matched.dropna(subset=["actual_ckwh", "predicted_ckwh"])
        if matched.empty:
            horizons_out[h_key] = {
                **base_entry,
                "metrics": _empty_horizon_metrics(),
                "daily": [],
                "hourly": [],
            }
            continue

        first_ts = matched["timestamp"].min()
        last_ts = matched["timestamp"].max()
        grid = pd.DataFrame(
            {
                "timestamp": to_utc_hourly_ns(
                    pd.date_range(start=first_ts, end=last_ts, freq="h", tz="UTC")
                )
            }
        )

        act_win = actuals.loc[
            (actuals["timestamp"] >= first_ts) & (actuals["timestamp"] <= last_ts)
        ]
        pred_cols = [
            "timestamp",
            "issued_at",
            "lead_hours",
            "predicted_ckwh",
            "predicted_unscaled_ckwh",
            "spike_risk",
            "baltic_wind_mw",
            "hydro_lv_mw",
        ]
        df_eval = pd.merge(grid, act_win, on="timestamp", how="left")
        df_eval = pd.merge(df_eval, best[pred_cols], on="timestamp", how="left")
        df_eval = df_eval.sort_values("timestamp").reset_index(drop=True)

        ts_utc = pd.to_datetime(df_eval["timestamp"], utc=True)
        ts_local = ts_utc.dt.tz_convert(tz)
        df_eval["_local_date"] = ts_local.dt.date
        seen_local_dates.update(df_eval["_local_date"].tolist())

        hourly_records: list[dict[str, Any]] = []
        for idx, row in df_eval.iterrows():
            actual_val = _clean_float(row.get("actual_ckwh"))
            pred_val = _clean_float(row.get("predicted_ckwh"))
            err_val = (
                _clean_float(pred_val - actual_val)
                if actual_val is not None and pred_val is not None
                else None
            )
            issued_val = row.get("issued_at")
            issued_str = (
                ensure_utc_timestamp(issued_val).strftime("%Y-%m-%dT%H:%M:%SZ")
                if pd.notna(issued_val)
                else None
            )
            spike_val = row.get("spike_risk")
            hourly_records.append(
                {
                    "timestamp": ts_utc.iloc[idx].strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "local_time": ts_local.iloc[idx].strftime("%Y-%m-%d %H:%M"),
                    "timestamp_ms": _ts_to_ms(ts_utc.iloc[idx]),
                    "issued_at": issued_str,
                    "lead_hours": _clean_float(row.get("lead_hours"), digits=2),
                    "actual_ckwh": actual_val,
                    "predicted_ckwh": pred_val,
                    "predicted_unscaled_ckwh": _clean_float(row.get("predicted_unscaled_ckwh")),
                    "error_ckwh": err_val,
                    "spike_risk": bool(spike_val) if pd.notna(spike_val) else False,
                    "baltic_wind_mw": _clean_float(row.get("baltic_wind_mw"), digits=2),
                    "hydro_lv_mw": _clean_float(row.get("hydro_lv_mw"), digits=2),
                }
            )

        daily_rows: list[dict[str, Any]] = []
        for local_date, grp in df_eval.groupby("_local_date", sort=True):
            act = grp["actual_ckwh"].dropna()
            pred = grp["predicted_ckwh"].dropna()
            unsc = grp["predicted_unscaled_ckwh"].dropna()
            both = grp.dropna(subset=["actual_ckwh", "predicted_ckwh"])

            act_avg = _clean_float(act.mean()) if not act.empty else None
            pred_avg = _clean_float(pred.mean()) if not pred.empty else None
            diff_avg = (
                _clean_float(pred_avg - act_avg)
                if act_avg is not None and pred_avg is not None
                else None
            )
            h_mae = (
                _clean_float(mean_absolute_error(both["actual_ckwh"], both["predicted_ckwh"]))
                if not both.empty
                else None
            )

            daily_rows.append(
                {
                    "date": local_date.isoformat(),
                    "hours": int(len(grp)),
                    "actual_avg_ckwh": act_avg,
                    "predicted_avg_ckwh": pred_avg,
                    "unscaled_avg_ckwh": _clean_float(unsc.mean()) if not unsc.empty else None,
                    "error_avg_ckwh": diff_avg,
                    "hourly_mae_ckwh": h_mae,
                    "actual_max_ckwh": _clean_float(act.max()) if not act.empty else None,
                    "predicted_max_ckwh": _clean_float(pred.max()) if not pred.empty else None,
                    "spike_hours": int(grp["spike_risk"].fillna(False).astype(bool).sum()),
                }
            )

        metrics = _compute_zone_metrics(df_eval, daily_rows)
        valid_leads = df_eval.dropna(subset=["actual_ckwh", "predicted_ckwh", "lead_hours"])
        metrics["avg_lead_hours"] = (
            _clean_float(valid_leads["lead_hours"].mean(), digits=2)
            if not valid_leads.empty
            else None
        )

        horizons_out[h_key] = {
            **base_entry,
            "metrics": metrics,
            "daily": daily_rows,
            "hourly": hourly_records,
        }

    return {
        "zone": z_lower.upper(),
        "timezone": tz_name,
        "unit": "c/kWh",
        "vat_included": False,
        "generated_at": generated_at,
        "history_days": int(history_days),
        "holidays": get_zone_holidays(z_lower, seen_local_dates),
        "archive_summary": archive_summary,
        "horizons": horizons_out,
    }


def export_zone_history(
    archive_df: pd.DataFrame,
    df_actuals: pd.DataFrame,
    zone: str,
    output_dir: str | Path,
    *,
    generated_at: str,
    now_utc: pd.Timestamp | str,
    history_days: int = DEFAULT_HISTORY_EXPORT_DAYS,
    horizons: dict[str, dict[str, Any]] = HORIZON_SPECS,
) -> dict[str, Any]:
    """Build multi-horizon history report and write strict JSON to <output>/<zone>/history.json."""
    report = build_zone_history_report(
        archive_df,
        df_actuals,
        zone,
        generated_at=generated_at,
        now_utc=now_utc,
        history_days=history_days,
        horizons=horizons,
    )
    out_path = Path(output_dir) / zone.lower() / "history.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2)
    out_path.write_text(text + "\n", encoding="utf-8")
    return report
