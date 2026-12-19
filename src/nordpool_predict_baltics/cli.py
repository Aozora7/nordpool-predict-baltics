"""Command-line interface for nordpool-predict-baltics."""

from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import typer
from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table

from nordpool_predict_baltics.archive import (
    DEFAULT_HISTORY_EXPORT_DAYS,
    append_predictions_to_archive,
    export_zone_history,
    extract_out_of_sample_predictions,
    load_prediction_archive,
    save_prediction_archive,
)
from nordpool_predict_baltics.backtest import run_backtest, write_backtest_json
from nordpool_predict_baltics.backtest_viz import render_backtest_html
from nordpool_predict_baltics.config import DEFAULT_HISTORY_START_DATE, ZONE_TIMEZONES, ZONES
from nordpool_predict_baltics.dataset import (
    backfill_dataset,
    load_dataset,
    save_dataset,
    update_dataset,
)
from nordpool_predict_baltics.exporter import export_index, export_zone_predictions
from nordpool_predict_baltics.features import add_derived_features, add_generation_derived_features
from nordpool_predict_baltics.logging_utils import setup_logging
from nordpool_predict_baltics.models.hydro_model import predict_missing_lv_hydro
from nordpool_predict_baltics.models.price_model import train_and_predict_zone_prices
from nordpool_predict_baltics.models.scaler import apply_spike_risk_scaler
from nordpool_predict_baltics.models.volatility_model import predict_daily_volatility
from nordpool_predict_baltics.models.wind_model import predict_missing_baltic_wind
from nordpool_predict_baltics.site_builder import build_site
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
    archive: Path | None = typer.Option(
        Path("data/prediction_archive.parquet"),
        help="Path to Parquet prediction archive for live accuracy history",
    ),
    history_days: int = typer.Option(
        DEFAULT_HISTORY_EXPORT_DAYS,
        help="Days of archived prediction history to export per zone",
    ),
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
    df_feat = add_generation_derived_features(df_feat)

    shared_metrics = {"wind": wind_metrics, "hydro": hydro_metrics}
    zone_metrics_map: dict[str, dict] = {}
    zone_forecasts: dict[str, dict] = {}
    new_archive_batches: list[pd.DataFrame] = []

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
        if archive is not None:
            new_archive_batches.append(
                extract_out_of_sample_predictions(df_window, zone, now_utc)
            )

    if archive is not None:
        archive_df = load_prediction_archive(archive)
        non_empty_batches = [batch for batch in new_archive_batches if not batch.empty]
        if non_empty_batches:
            new_rows = pd.concat(non_empty_batches, ignore_index=True)
            archive_df = append_predictions_to_archive(archive_df, new_rows, now_utc=now_utc)
            save_prediction_archive(archive_df, archive)
        for zone in zone_list:
            export_zone_history(
                archive_df,
                df_raw,
                zone,
                output,
                generated_at=generated_at,
                now_utc=now_utc,
                history_days=history_days,
            )

    export_index(
        output,
        generated_at=generated_at,
        zones=zone_list,
        zone_metrics=zone_metrics_map,
        shared_metrics=shared_metrics,
        include_history=(archive is not None),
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


@app.command()
def backtest(
    db: Path = typer.Option(Path("data/history.parquet"), help="Path to Parquet dataset"),
    cutoff: str | None = typer.Option(
        None, help="Training cutoff YYYY-MM-DD (UTC 00:00); defaults to 7 days ago"
    ),
    days: int = typer.Option(7, help="Number of days after cutoff to predict and evaluate"),
    zones: str = typer.Option("lv,ee,lt", help="Comma-separated bidding zones (lv,ee,lt)"),
    output: Path = typer.Option(
        Path("output/backtest"), help="Output directory for HTML & JSON reports"
    ),
    fetch_elering: bool = typer.Option(
        True,
        "--fetch-elering/--no-fetch-elering",
        help="Fetch fresh actual spot prices from Elering NPS API",
    ),
) -> None:
    """Run a point-in-time backtest against actual spot prices and render an HTML report."""
    load_dotenv()
    setup_logging()
    if not db.exists():
        console.print(f"[red]Dataset not found:[/red] {db}")
        raise typer.Exit(code=1)

    zone_list = _parse_zones(zones)
    now_utc = ensure_utc_timestamp(pd.Timestamp.now("UTC"))
    cutoff_utc = (
        ensure_utc_timestamp(f"{cutoff}T00:00:00Z")
        if cutoff
        else now_utc.normalize() - pd.Timedelta(days=7)
    )

    df_raw = load_dataset(db)
    report = run_backtest(
        df_raw,
        cutoff_utc,
        horizon_days=days,
        zones=tuple(zone_list),
        fetch_elering=fetch_elering,
    )

    json_path = write_backtest_json(report, output / "backtest_report.json")
    html_path = render_backtest_html(report, output / "backtest_report.html")

    def _fmt(val: float | None, digits: int = 2) -> str:
        return f"{val:.{digits}f}" if val is not None else "N/A"

    metrics_table = Table(
        title=(
            f"Backtest Summary ({report['cutoff_utc'][:10]} .. {report['eval_end_utc'][:10]}, "
            f"actuals: {report['actuals_source']})"
        )
    )
    metrics_table.add_column("Zone", style="cyan")
    metrics_table.add_column("Eval Hrs", justify="right")
    metrics_table.add_column("Hourly MAE", justify="right")
    metrics_table.add_column("Hourly RMSE", justify="right")
    metrics_table.add_column("Daily Avg MAE", justify="right")
    metrics_table.add_column("Bias", justify="right")
    metrics_table.add_column("Hourly R²", justify="right")
    metrics_table.add_column("Unscaled MAE", justify="right")

    for zone in zone_list:
        m = report["zones"][zone]["metrics"]
        bias_str = f"{m['bias_ckwh']:+.2f}" if m["bias_ckwh"] is not None else "N/A"
        metrics_table.add_row(
            zone.upper(),
            str(m["evaluated_hours"]),
            _fmt(m["mae_ckwh"]),
            _fmt(m["rmse_ckwh"]),
            _fmt(m["daily_avg_mae_ckwh"]),
            bias_str,
            _fmt(m["r2"], 3),
            _fmt(m["unscaled_mae_ckwh"]),
        )
    console.print(metrics_table)

    primary = zone_list[0]
    daily_table = Table(
        title=f"{primary.upper()} Daily Predicted vs. Actual (c/kWh ex-VAT)"
    )
    daily_table.add_column("Local Date", style="cyan")
    daily_table.add_column("Actual Avg", justify="right")
    daily_table.add_column("Pred Avg", justify="right")
    daily_table.add_column("Diff", justify="right")
    daily_table.add_column("Hourly MAE", justify="right")
    daily_table.add_column("Spike Hrs", justify="right")

    for row in report["zones"][primary]["daily"]:
        diff_str = (
            f"{row['error_avg_ckwh']:+.2f}" if row["error_avg_ckwh"] is not None else "N/A"
        )
        daily_table.add_row(
            row["date"],
            _fmt(row["actual_avg_ckwh"]),
            _fmt(row["predicted_avg_ckwh"]),
            diff_str,
            _fmt(row["hourly_mae_ckwh"]),
            str(row["spike_hours"]),
        )
    console.print(daily_table)
    console.print(f"[green]HTML report:[/green] {html_path}")
    console.print(f"[green]JSON report:[/green] {json_path}")


@app.command("build-site")
def build_site_cmd(
    site: Path = typer.Option(Path("site"), help="Static site source directory"),
    output: Path = typer.Option(Path("output"), help="Prediction JSON output directory"),
    dest: Path = typer.Option(Path("_site"), help="Destination directory for assembled site"),
    allow_missing_data: bool = typer.Option(
        False,
        help="Allow building site before prediction JSON exists",
    ),
) -> None:
    """Assemble static GitHub Pages site and published JSON files into dest."""
    setup_logging()
    built_path = build_site(
        site,
        output,
        dest,
        allow_missing_data=allow_missing_data,
    )
    console.print(f"[green]Site built:[/green] {built_path}")


if __name__ == "__main__":
    app()
