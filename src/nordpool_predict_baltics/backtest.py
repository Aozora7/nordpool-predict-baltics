"""Point-in-time historical backtesting against actual Elering spot prices."""

import json
import logging
import math
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from nordpool_predict_baltics.config import ZONE_TIMEZONES, ZONES
from nordpool_predict_baltics.features import add_derived_features, add_generation_derived_features
from nordpool_predict_baltics.models.hydro_model import predict_missing_lv_hydro
from nordpool_predict_baltics.models.price_model import train_and_predict_zone_prices
from nordpool_predict_baltics.models.scaler import apply_spike_risk_scaler
from nordpool_predict_baltics.models.volatility_model import predict_daily_volatility
from nordpool_predict_baltics.models.wind_model import predict_missing_baltic_wind
from nordpool_predict_baltics.sources import ensure_utc_timestamp, to_utc_hourly_ns
from nordpool_predict_baltics.sources.prices import fetch_spot_prices

logger = logging.getLogger(__name__)

FUTURE_MASK_COLS = (
    "price_lv",
    "price_ee",
    "price_lt",
    "baltic_wind_mw",
    "wind_lv_mw",
    "wind_ee_mw",
    "wind_lt_mw",
    "hydro_lv_mw",
)
CUTOFF_FFILL_COLS = (
    "fi_nuclear_mw",
    "border_FI_EE",
    "border_SE4_LT",
    "baltic_import_capacity_mw",
)


def _clean_float(value: Any, *, digits: int | None = 4) -> float | None:
    if value is None or pd.isna(value):
        return None
    f = float(value)
    if not math.isfinite(f):
        return None
    return round(f, digits) if digits is not None else f


def _ts_to_ms(ts: pd.Timestamp) -> int:
    utc_ts = ts.tz_convert("UTC") if ts.tzinfo else ts.tz_localize("UTC")
    epoch = pd.Timestamp("1970-01-01", tz="UTC")
    return int((utc_ts - epoch) // pd.Timedelta("1ms"))


def mask_dataset_at_cutoff(
    df_raw: pd.DataFrame,
    cutoff_utc: pd.Timestamp,
    eval_end_utc: pd.Timestamp,
) -> pd.DataFrame:
    """Slice dataset up to eval_end_utc and mask post-cutoff targets/actuals."""
    cutoff_ts = ensure_utc_timestamp(cutoff_utc)
    eval_end_ts = ensure_utc_timestamp(eval_end_utc)

    out = df_raw.copy()
    out["timestamp"] = to_utc_hourly_ns(out["timestamp"])
    out = (
        out[out["timestamp"] <= eval_end_ts]
        .sort_values("timestamp")
        .drop_duplicates(subset=["timestamp"])
        .reset_index(drop=True)
    )

    future_mask = out["timestamp"] >= cutoff_ts
    for col in FUTURE_MASK_COLS:
        if col in out.columns:
            out.loc[future_mask, col] = np.nan

    for col in CUTOFF_FFILL_COLS:
        if col not in out.columns:
            continue
        out.loc[future_mask, col] = np.nan
        pre_vals = out.loc[~future_mask, col].dropna()
        if not pre_vals.empty:
            out.loc[future_mask, col] = float(pre_vals.iloc[-1])

    return out


def _fetch_actual_prices(
    df_raw: pd.DataFrame,
    cutoff_ts: pd.Timestamp,
    eval_end_ts: pd.Timestamp,
    *,
    zones: tuple[str, ...],
    fetch_elering: bool,
) -> tuple[pd.DataFrame, str]:
    price_cols = [f"price_{z}" for z in zones]
    raw = df_raw.copy()
    raw["timestamp"] = to_utc_hourly_ns(raw["timestamp"])
    window = raw[(raw["timestamp"] >= cutoff_ts) & (raw["timestamp"] <= eval_end_ts)].copy()
    keep_cols = ["timestamp"] + [c for c in price_cols if c in window.columns]
    cached = window[keep_cols].drop_duplicates(subset=["timestamp"]).set_index("timestamp")
    for col in price_cols:
        if col not in cached.columns:
            cached[col] = np.nan

    source = "Parquet cache"
    if fetch_elering:
        try:
            fresh = fetch_spot_prices(cutoff_ts, eval_end_ts, zones=zones)
            if not fresh.empty:
                fresh["timestamp"] = to_utc_hourly_ns(fresh["timestamp"])
                fresh_idx = fresh.drop_duplicates(subset=["timestamp"]).set_index("timestamp")
                cached = fresh_idx.combine_first(cached)
                source = "Elering NPS API"
            else:
                logger.warning("Elering returned empty actuals; using Parquet cache")
        except Exception as exc:
            logger.warning("Elering actuals fetch failed (%s); using Parquet cache", exc)

    return cached.reset_index().sort_values("timestamp").reset_index(drop=True), source


def _compute_zone_metrics(
    df_eval: pd.DataFrame,
    daily_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    valid = df_eval.dropna(subset=["actual_ckwh", "predicted_ckwh"])
    evaluated_hours = int(len(valid))
    spike_hours = int(df_eval["spike_risk"].fillna(False).sum())

    if evaluated_hours == 0:
        return {
            "evaluated_hours": 0,
            "spike_hours": spike_hours,
            "mae_ckwh": None,
            "rmse_ckwh": None,
            "bias_ckwh": None,
            "r2": None,
            "pearson_r": None,
            "unscaled_mae_ckwh": None,
            "unscaled_rmse_ckwh": None,
            "daily_avg_mae_ckwh": None,
        }

    y_true = valid["actual_ckwh"].to_numpy(dtype=float)
    y_pred = valid["predicted_ckwh"].to_numpy(dtype=float)
    y_unscaled = valid["predicted_unscaled_ckwh"].to_numpy(dtype=float)

    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    bias = float(np.mean(y_pred - y_true))
    unscaled_mae = float(mean_absolute_error(y_true, y_unscaled))
    unscaled_rmse = float(np.sqrt(mean_squared_error(y_true, y_unscaled)))

    r2: float | None = None
    pearson_r: float | None = None
    if evaluated_hours >= 2 and np.std(y_true) > 0:
        r2 = _clean_float(r2_score(y_true, y_pred))
        if np.std(y_pred) > 0:
            pearson_r = _clean_float(np.corrcoef(y_true, y_pred)[0, 1])

    full_day_diffs = [
        abs(d["error_avg_ckwh"])
        for d in daily_rows
        if d["hours"] >= 12 and d["error_avg_ckwh"] is not None
    ]
    daily_diffs = full_day_diffs or [
        abs(d["error_avg_ckwh"]) for d in daily_rows if d["error_avg_ckwh"] is not None
    ]
    daily_avg_mae = _clean_float(np.mean(daily_diffs)) if daily_diffs else None

    return {
        "evaluated_hours": evaluated_hours,
        "spike_hours": spike_hours,
        "mae_ckwh": _clean_float(mae),
        "rmse_ckwh": _clean_float(rmse),
        "bias_ckwh": _clean_float(bias),
        "r2": r2,
        "pearson_r": pearson_r,
        "unscaled_mae_ckwh": _clean_float(unscaled_mae),
        "unscaled_rmse_ckwh": _clean_float(unscaled_rmse),
        "daily_avg_mae_ckwh": daily_avg_mae,
    }


def run_backtest(
    df_raw: pd.DataFrame,
    cutoff_utc: pd.Timestamp | str,
    *,
    horizon_days: int = 7,
    zones: tuple[str, ...] = ZONES,
    fetch_elering: bool = True,
) -> dict[str, Any]:
    """Run point-in-time backtest from cutoff_utc for horizon_days and compare to actuals."""
    if horizon_days < 1:
        raise ValueError("horizon_days must be >= 1")

    cutoff_ts = ensure_utc_timestamp(cutoff_utc).floor("h")
    eval_end_ts = cutoff_ts + pd.Timedelta(days=horizon_days) - pd.Timedelta(hours=1)

    raw_norm = df_raw.copy()
    raw_norm["timestamp"] = to_utc_hourly_ns(raw_norm["timestamp"])
    if not (raw_norm["timestamp"] < cutoff_ts).any():
        raise ValueError(f"No historical rows found strictly before cutoff {cutoff_ts}")
    eval_avail = raw_norm[
        (raw_norm["timestamp"] >= cutoff_ts) & (raw_norm["timestamp"] <= eval_end_ts)
    ]
    if eval_avail.empty:
        raise ValueError(f"No feature rows found in window {cutoff_ts}..{eval_end_ts}")

    actuals_df, actuals_source = _fetch_actual_prices(
        raw_norm,
        cutoff_ts,
        eval_end_ts,
        zones=tuple(zones),
        fetch_elering=fetch_elering,
    )

    df_masked = mask_dataset_at_cutoff(raw_norm, cutoff_ts, eval_end_ts)
    df_feat = add_derived_features(df_masked)
    df_feat, wind_metrics = predict_missing_baltic_wind(df_feat)
    df_feat, hydro_metrics = predict_missing_lv_hydro(df_feat)
    df_feat = add_generation_derived_features(df_feat)

    zone_reports: dict[str, Any] = {}
    for zone in zones:
        df_z = df_feat.copy()
        df_z["volatile_likelihood"] = predict_daily_volatility(df_z, zone)

        df_hist = df_z.loc[df_z["timestamp"] < cutoff_ts]
        df_eval = df_z.loc[
            (df_z["timestamp"] >= cutoff_ts) & (df_z["timestamp"] <= eval_end_ts)
        ].copy()

        unscaled_preds, train_metrics = train_and_predict_zone_prices(df_z, df_eval, zone)
        df_eval["predicted_unscaled_ckwh"] = unscaled_preds
        df_eval = apply_spike_risk_scaler(
            df_eval,
            df_hist,
            zone,
            now_utc=cutoff_ts - pd.Timedelta(hours=1),
        )

        price_col = f"price_{zone}"
        actual_map = actuals_df[["timestamp", price_col]].rename(columns={price_col: "actual_ckwh"})
        df_eval = pd.merge(df_eval, actual_map, on="timestamp", how="left")
        df_eval = df_eval.sort_values("timestamp").reset_index(drop=True)

        tz = ZoneInfo(ZONE_TIMEZONES[zone])
        ts_utc = pd.to_datetime(df_eval["timestamp"], utc=True)
        ts_local = ts_utc.dt.tz_convert(tz)
        df_eval["_local_date"] = ts_local.dt.date

        hourly_records: list[dict[str, Any]] = []
        for idx, row in df_eval.iterrows():
            actual_val = _clean_float(row.get("actual_ckwh"))
            pred_val = _clean_float(row.get("predicted_ckwh"))
            err_val = (
                _clean_float(pred_val - actual_val)
                if actual_val is not None and pred_val is not None
                else None
            )
            hourly_records.append(
                {
                    "timestamp": ts_utc.iloc[idx].strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "local_time": ts_local.iloc[idx].strftime("%Y-%m-%d %H:%M"),
                    "timestamp_ms": _ts_to_ms(ts_utc.iloc[idx]),
                    "actual_ckwh": actual_val,
                    "predicted_ckwh": pred_val,
                    "predicted_unscaled_ckwh": _clean_float(row.get("predicted_unscaled_ckwh")),
                    "error_ckwh": err_val,
                    "spike_risk": bool(row.get("spike_risk", False)),
                    "volatile_likelihood": _clean_float(row.get("volatile_likelihood")),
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
                    "spike_hours": int(grp["spike_risk"].fillna(False).sum()),
                }
            )

        eval_metrics = _compute_zone_metrics(df_eval, daily_rows)
        zone_reports[zone] = {
            "zone": zone.upper(),
            "timezone": ZONE_TIMEZONES[zone],
            "metrics": eval_metrics,
            "train_metrics": train_metrics,
            "daily": daily_rows,
            "hourly": hourly_records,
        }

    generated_at = ensure_utc_timestamp(pd.Timestamp.now("UTC")).strftime("%Y-%m-%dT%H:%M:%SZ")
    return {
        "generated_at": generated_at,
        "cutoff_utc": cutoff_ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "eval_end_utc": eval_end_ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "horizon_days": horizon_days,
        "unit": "c/kWh",
        "vat_included": False,
        "actuals_source": actuals_source,
        "shared_metrics": {"wind": wind_metrics, "hydro": hydro_metrics},
        "zones": zone_reports,
    }


def write_backtest_json(report: dict[str, Any], path: str | Path) -> Path:
    """Write backtest report to strict JSON."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2)
    out_path.write_text(text + "\n", encoding="utf-8")
    return out_path
