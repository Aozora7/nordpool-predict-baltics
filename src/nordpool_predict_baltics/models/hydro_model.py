"""Stage 1b: Latvia Daugava run-of-river hydro generation XGBoost sub-model."""

import logging

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor

from nordpool_predict_baltics.features import hydro_feature_cols

logger = logging.getLogger(__name__)


def predict_missing_lv_hydro(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, float]]:
    """Train Latvia hydro regressor on observed hours and fill missing/future hydro_lv_mw."""
    out = df.copy()
    feat_cols = hydro_feature_cols(out)
    target_col = "hydro_lv_mw"

    if target_col not in out.columns or not feat_cols:
        raise ValueError("Missing hydro_lv_mw or hydrology features")

    core_required = [c for c in ["river_daugava_m3s", "hydro_precip_5d_mean"] if c in feat_cols] + [
        target_col
    ]
    train_df = out.dropna(subset=core_required).copy()
    if len(train_df) < 48:
        raise ValueError(f"Insufficient training rows for hydro model: {len(train_df)}")

    X = train_df[feat_cols]
    y = train_df[target_col].astype(float)

    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.1, shuffle=False)

    es_params = {
        "n_estimators": 2000,
        "max_depth": 5,
        "learning_rate": 0.03,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "early_stopping_rounds": 50,
        "objective": "reg:squarederror",
        "eval_metric": "rmse",
        "tree_method": "hist",
        "n_jobs": -1,
        "random_state": 42,
    }
    es_model = XGBRegressor(**es_params)
    es_model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)

    val_pred = np.clip(es_model.predict(X_val), 0.0, None)
    mae_mw = float(mean_absolute_error(y_val, val_pred))
    r2 = float(r2_score(y_val, val_pred))
    best_iter = max(50, int(getattr(es_model, "best_iteration", 200) or 200))

    final_params = {k: v for k, v in es_params.items() if k != "early_stopping_rounds"}
    final_params["n_estimators"] = best_iter
    final_model = XGBRegressor(**final_params)
    final_model.fit(X, y, verbose=False)

    missing_mask = out[target_col].isna()
    if core_required:
        missing_mask &= out[[c for c in core_required if c != target_col]].notna().all(axis=1)

    if missing_mask.any():
        preds = np.clip(final_model.predict(out.loc[missing_mask, feat_cols]), 0.0, None)
        out.loc[missing_mask, target_col] = preds

    metrics = {
        "mae_mw": round(mae_mw, 3),
        "r2": round(r2, 4),
        "best_iteration": float(best_iter),
        "train_rows": float(len(train_df)),
        "filled_rows": float(int(missing_mask.sum())),
    }
    logger.info(
        "Hydro model: val MAE=%.1f MW, R²=%.3f, filled %d hours",
        mae_mw,
        r2,
        int(missing_mask.sum()),
    )
    return out, metrics
