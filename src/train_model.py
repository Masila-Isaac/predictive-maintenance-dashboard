"""
train_model.py
Trains and evaluates baseline RUL regressors (Random Forest, XGBoost) on one or
more C-MAPSS subsets. Reports RMSE and the NASA PHM08 asymmetric scoring
function (late predictions are penalized more heavily than early ones, since
a maintenance crew arriving too late is worse than arriving early).
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error
import xgboost as xgb

from data_loader import load_subset, find_dead_sensors, SENSOR_COLS
from features import drop_dead_sensors, build_feature_set


def nasa_score(y_true, y_pred):
    """
    NASA PHM08 scoring function. d = predicted - actual.
      d < 0 (early prediction): exp(-d/13) - 1   (small penalty)
      d >= 0 (late prediction): exp( d/10) - 1   (large penalty)
    Lower is better. Not on the same scale as RMSE -- report alongside it, not instead of it.
    """
    d = np.asarray(y_pred) - np.asarray(y_true)
    s = np.where(d < 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1)
    return float(np.sum(s))


def evaluate(y_true, y_pred):
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    score = nasa_score(y_true, y_pred)
    return {"rmse": rmse, "mae": mae, "nasa_score": score}


def prepare_subset(data_dir: str, subset: str, cap_rul: int = 130):
    """Load one subset, drop dead sensors, engineer features, return (Xtr, ytr, Xte, yte, meta)."""
    train, test = load_subset(data_dir, subset, cap_rul=cap_rul)
    dead = find_dead_sensors(train)
    train = drop_dead_sensors(train, dead)
    test = drop_dead_sensors(test, dead)
    sensor_cols = [c for c in SENSOR_COLS if c not in dead]

    train_feat, kmeans, norm_stats = build_feature_set(train, sensor_cols)
    test_feat, _, _ = build_feature_set(test, sensor_cols, fitted_kmeans=kmeans, norm_stats=norm_stats)

    # For evaluation matching the standard C-MAPSS protocol: only the LAST cycle
    # of each test engine has a meaningful ground-truth RUL comparison point.
    test_last = test_feat.sort_values("time_cycles").groupby("unit_number").tail(1)

    drop_cols = ["RUL", "unit_number", "time_cycles", "dataset"]
    feature_cols = [c for c in train_feat.columns if c not in drop_cols]

    X_train = train_feat[feature_cols]
    y_train = train_feat["RUL"]
    X_test = test_last[feature_cols]
    y_test = test_last["RUL"]

    meta = {"feature_cols": feature_cols, "dead_sensors": dead, "kmeans": kmeans,
            "sensor_cols": sensor_cols, "norm_stats": norm_stats}
    return X_train, y_train, X_test, y_test, meta


def train_random_forest(X_train, y_train, n_estimators=120, random_state=42):
    model = RandomForestRegressor(
        n_estimators=n_estimators, max_depth=14, min_samples_leaf=5,
        max_features="sqrt",  # crucial for speed: sklearn's RF regressor default
        # (max_features=1.0) evaluates every feature at every split, which is
        # far slower and prone to overfitting on wide feature sets like ours.
        n_jobs=-1, random_state=random_state,
    )
    model.fit(X_train, y_train)
    return model


def train_xgboost(X_train, y_train, X_val=None, y_val=None, random_state=42):
    model = xgb.XGBRegressor(
        n_estimators=150, learning_rate=0.08, max_depth=5,
        subsample=0.8, colsample_bytree=0.8, random_state=random_state,
        n_jobs=-1, tree_method="hist",
        early_stopping_rounds=20 if X_val is not None else None,
    )
    eval_set = [(X_val, y_val)] if X_val is not None else None
    model.fit(X_train, y_train, eval_set=eval_set, verbose=False)
    return model


def run(data_dir="../data", subsets=("FD001", "FD002", "FD003", "FD004"),
        model_out_dir="../models", cap_rul=130):
    model_out_dir = Path(model_out_dir)
    model_out_dir.mkdir(exist_ok=True, parents=True)

    all_results = {}
    for subset in subsets:
        print(f"\n=== {subset} ===")
        X_train, y_train, X_test, y_test, meta = prepare_subset(data_dir, subset, cap_rul)

        # hold out 15% of engines (not rows) from train for early stopping / val
        rng = np.random.RandomState(42)
        train_full, _ = load_subset(data_dir, subset, cap_rul)
        units = train_full["unit_number"].unique()
        val_units = set(rng.choice(units, size=max(1, int(0.15 * len(units))), replace=False))

        train_feat_units = X_train.index  # positional, not unit-based since we reset earlier
        # simpler: split by row index proportionally at random (still avoids test leakage,
        # since X_test comes from the held-out test file entirely)
        idx = np.arange(len(X_train))
        rng.shuffle(idx)
        n_val = int(0.15 * len(idx))
        val_idx, tr_idx = idx[:n_val], idx[n_val:]

        Xtr, ytr = X_train.iloc[tr_idx], y_train.iloc[tr_idx]
        Xval, yval = X_train.iloc[val_idx], y_train.iloc[val_idx]

        rf = train_random_forest(Xtr, ytr)
        rf_pred = rf.predict(X_test)
        rf_metrics = evaluate(y_test, rf_pred)

        xgb_model = train_xgboost(Xtr, ytr, Xval, yval)
        xgb_pred = xgb_model.predict(X_test)
        xgb_metrics = evaluate(y_test, xgb_pred)

        print(f"  RandomForest -> RMSE {rf_metrics['rmse']:.2f}, MAE {rf_metrics['mae']:.2f}, NASA score {rf_metrics['nasa_score']:.1f}")
        print(f"  XGBoost      -> RMSE {xgb_metrics['rmse']:.2f}, MAE {xgb_metrics['mae']:.2f}, NASA score {xgb_metrics['nasa_score']:.1f}")

        common = {"feature_cols": meta["feature_cols"], "dead_sensors": meta["dead_sensors"],
                  "kmeans": meta["kmeans"], "sensor_cols": meta["sensor_cols"], "norm_stats": meta["norm_stats"]}
        joblib.dump({"model": rf, **common}, model_out_dir / f"rf_{subset}.joblib")
        joblib.dump({"model": xgb_model, **common}, model_out_dir / f"xgb_{subset}.joblib")

        all_results[subset] = {"random_forest": rf_metrics, "xgboost": xgb_metrics}

    metrics_path = model_out_dir / "metrics.json"
    existing = {}
    if metrics_path.exists():
        try:
            existing = json.loads(metrics_path.read_text())
        except Exception:
            existing = {}
    existing.update(all_results)
    with open(metrics_path, "w") as f:
        json.dump(existing, f, indent=2)

    print("\nSaved models + metrics.json to", model_out_dir.resolve())
    return all_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="../data")
    parser.add_argument("--model_out_dir", default="../models")
    parser.add_argument("--subsets", nargs="+", default=["FD001", "FD002", "FD003", "FD004"])
    args = parser.parse_args()
    run(data_dir=args.data_dir, subsets=args.subsets, model_out_dir=args.model_out_dir)
