"""Command-line interface for nordpool-predict-baltics."""

from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import typer
from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table

from nordpool_predict_baltics.config import DEFAULT_HISTORY_START_DATE, ZONE_TIMEZONES, ZONES
from nordpool_predict_baltics.dataset import (
    backfill_dataset,
    load_dataset,
    save_dataset,
    update_dataset,
)
from nordpool_predict_baltics.exporter import export_index, export_zone_predictions
from nordpool_predict_baltics.features import add_derived_features
from nordpool_predict_baltics.logging_utils import setup_logging
from nordpool_predict_baltics.models.hydro_model import predict_missing_lv_hydro
from nordpool_predict_baltics.models.price_model import train_and_predict_zone_prices
from nordpool_predict_baltics.models.scaler import apply_spike_risk_scaler
from nordpool_predict_baltics.models.volatility_model import predict_daily_volatility
from nordpool_predict_baltics.models.wind_model import predict_missing_baltic_wind
from nordpool_predict_baltics.sources import ensure_utc_timestamp

app = typer.Typer(
    name="nordpool-predict-baltics",
    help="Baltic Nord Pool hourly spot price predictor (LV, EE, LT).",
    add_completion=False,
)
console = Console()


def _parse_zones(zones_arg: str) -> list[str]:
    parsed = [z.strip().lower() for z in zones_arg.split(",") if z.strip()]
    invalid = [z for z in parsed if z not in ZONES]
    if not parsed or invalid:
        raise typer.BadParameter(f"Invalid zones: {invalid}. Supported: {', '.join(ZONES)}")
    return list(dict.fromkeys(parsed))


@app.command()
def backfill(
    start_date: str = typer.Option(DEFAULT_HISTORY_START_DATE, help="History start YYYY-MM-DD"),
    db: Path = typer.Option(Path("data/history.parquet"), help="Path to Parquet dataset"),
    forecast_days: int = typer.Option(7, help="Days ahead to include in timeline"),
) -> None:
    """Backfill full Baltic historical and forecast dataset into Parquet."""
    load_dotenv()
    setup_logging()
    df = backfill_dataset(start_date=start_date, path=db, forecast_days=forecast_days)
    console.print(
        f"[green]Backfill complete:[/green] {len(df)} hourly rows saved to [bold]{db}[/bold]"
    )


@app.command()
def inspect(
    db: Path = typer.Option(Path("data/history.parquet"), help="Path to Parquet dataset"),
) -> None:
    """Inspect Parquet dataset coverage, completeness, and latest values."""
    setup_logging()
    if not db.exists():
        console.print(f"[red]Dataset not found:[/red] {db}")
        raise typer.Exit(code=1)

    df = load_dataset(db)
    table = Table(title=f"Dataset Summary: {db}")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="white")
    table.add_row("Total rows", str(len(df)))
    table.add_row("Columns", str(len(df.columns)))
    table.add_row("Start (UTC)", str(df["timestamp"].min()))
    table.add_row("End (UTC)", str(df["timestamp"].max()))

    for col in [
        "price_lv",
        "price_ee",
        "price_lt",
        "baltic_wind_mw",
        "hydro_lv_mw",
        "fi_nuclear_mw",
        "baltic_import_capacity_mw",
        "river_daugava_m3s",
        "t_lv_riga",
    ]:
        if col in df.columns:
            non_null = int(df[col].notna().sum())
            last_ts = df.loc[df[col].notna(), "timestamp"].max() if non_null > 0 else "N/A"
            table.add_row(f"{col} (non-null / last)", f"{non_null} / {last_ts}")

    console.print(table)


@app.command()
def run(
    db: Path = typer.Option(Path("data/history.parquet"), help="Path to Parquet dataset"),
    output: Path = typer.Option(Path("output"), help="Output directory for JSON predictions"),
    zones: str = typer.Option("lv,ee,lt", help="Comma-separated bidding zones (lv,ee,lt)"),
    start_date: str = typer.Option(
        DEFAULT_HISTORY_START_DATE, help="Backfill start date if db is missing"
    ),
    lookback_days: int = typer.Option(7, help="Incremental update lookback days"),
    forecast_days: int = typer.Option(7, help="Forecast horizon days ahead"),
) -> None:
    """Update dataset, train Stage 1-3 XGBoost models, and export strict JSON predictions."""
    load_dotenv()
    logger = setup_logging()
    zone_list = _parse_zones(zones)
    now_utc = ensure_utc_timestamp(pd.Timestamp.now("UTC"))
    generated_at = now_utc.strftime("%Y-%m-%dT%H:%M:%SZ")

    if db.exists():
        logger.info("Loading existing dataset from %s", db)
        df_existing = load_dataset(db)
        df_raw = update_dataset(
            df_existing,
            lookback_days=lookback_days,
            forecast_days=forecast_days,
        )
    else:
        logger.info("Dataset %s not found; running initial backfill from %s", db, start_date)
        df_raw = backfill_dataset(
            start_date=start_date,
            path=None,
            forecast_days=forecast_days,
        )

    # Save raw dataset BEFORE filling future wind/hydro predictions so history stays clean
    save_dataset(df_raw, db)

    # Derived features + Stage 1 wind & hydro sub-models
    df_feat = add_derived_features(df_raw)
    df_feat, wind_metrics = predict_missing_baltic_wind(df_feat)
    df_feat, hydro_metrics = predict_missing_lv_hydro(df_feat)

    shared_metrics = {"wind": wind_metrics, "hydro": hydro_metrics}
    zone_metrics_map: dict[str, dict] = {}
    zone_forecasts: dict[str, dict] = {}

    for zone in zone_list:
        df_z = df_feat.copy()
        df_z["volatile_likelihood"] = predict_daily_volatility(df_z, zone)

        tz = ZoneInfo(ZONE_TIMEZONES[zone])
        yesterday_local = (now_utc.tz_convert(tz).date()) - pd.Timedelta(days=1)
        window_start_local = datetime(
            yesterday_local.year, yesterday_local.month, yesterday_local.day, tzinfo=tz
        )
        window_start_utc = ensure_utc_timestamp(pd.Timestamp(window_start_local).tz_convert("UTC"))
        window_mask = df_z["timestamp"] >= window_start_utc
        df_window = df_z.loc[window_mask].copy()

        unscaled_preds, price_metrics = train_and_predict_zone_prices(df_z, df_window, zone)
        df_window["predicted_unscaled_ckwh"] = unscaled_preds
        df_window = apply_spike_risk_scaler(df_window, df_z, zone, now_utc=now_utc)

        zone_metrics_map[zone] = price_metrics
        zone_forecasts[zone] = export_zone_predictions(
            df_window,
            zone,
            output,
            generated_at=generated_at,
            model_metrics=price_metrics,
            now_utc=now_utc,
        )

    export_index(
        output,
        generated_at=generated_at,
        zones=zone_list,
        zone_metrics=zone_metrics_map,
        shared_metrics=shared_metrics,
    )

    # Print summary tables
    metrics_table = Table(title="Model Evaluation Summary (c/kWh ex-VAT)")
    metrics_table.add_column("Zone", style="cyan")
    metrics_table.add_column("30d Holdout MAE", justify="right")
    metrics_table.add_column("30d Holdout R²", justify="right")
    metrics_table.add_column("Random 10% MAE", justify="right")
    metrics_table.add_column("Random 10% R²", justify="right")
    metrics_table.add_column("Train Rows", justify="right")
    for zone in zone_list:
        m = zone_metrics_map[zone]
        metrics_table.add_row(
            zone.upper(),
            f"{m['holdout_30d_mae_ckwh']:.2f}",
            f"{m['holdout_30d_r2']:.3f}",
            f"{m['random_10pct_mae_ckwh']:.2f}",
            f"{m['random_10pct_r2']:.3f}",
            str(int(m["train_rows"])),
        )
    console.print(metrics_table)

    daily_table = Table(title="Daily Average Predicted Spot Prices (c/kWh ex-VAT)")
    daily_table.add_column("Date", style="cyan")
    for zone in zone_list:
        daily_table.add_column(f"{zone.upper()} Avg", justify="right")

    by_date: dict[str, dict[str, float | None]] = {}
    for zone in zone_list:
        for rec in zone_forecasts[zone]["daily_averages"]:
            by_date.setdefault(rec["date"], {})[zone] = rec["avg_predicted_ckwh"]

    for dt_str in sorted(by_date):
        row_vals = [
            f"{by_date[dt_str].get(z):.2f}" if by_date[dt_str].get(z) is not None else "N/A"
            for z in zone_list
        ]
        daily_table.add_row(dt_str, *row_vals)
    console.print(daily_table)


if __name__ == "__main__":
    app()
