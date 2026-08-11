"""
predict.py
Loads a saved XGBoost/RF model bundle (produced by train_model.py) and scores
new engine trajectories. Used by the Streamlit dashboard.
"""

import joblib
import numpy as np
import pandas as pd

from data_loader import SENSOR_COLS
from features import drop_dead_sensors, build_feature_set


def load_model_bundle(path: str):
    """Returns dict with keys: model, feature_cols, dead_sensors, kmeans, sensor_cols, norm_stats."""
    return joblib.load(path)


def prepare_and_predict(model_bundle: dict, raw_df: pd.DataFrame) -> pd.DataFrame:
    """
    raw_df: dataframe with unit_number, time_cycles, op_setting_1-3, sensor_1-21
            (i.e. same schema as the raw C-MAPSS files -- one or more engines,
            one row per cycle).
    Returns raw_df's last cycle per engine, with a 'predicted_RUL' column added.
    """
    df = drop_dead_sensors(raw_df, model_bundle["dead_sensors"])
    sensor_cols = model_bundle["sensor_cols"]

    feat, _, _ = build_feature_set(
        df, sensor_cols,
        fitted_kmeans=model_bundle["kmeans"],
        norm_stats=model_bundle["norm_stats"],
    )

    last = feat.sort_values("time_cycles").groupby("unit_number").tail(1).copy()
    X = last[model_bundle["feature_cols"]]
    last["predicted_RUL"] = model_bundle["model"].predict(X)
    return last


def health_status(predicted_rul: float, healthy_thresh: float = 60, warning_thresh: float = 25) -> str:
    """Maps a predicted RUL to a traffic-light health status.

    Thresholds are intentionally conservative (biased toward flagging earlier):
    the NASA scoring function used in evaluation penalizes late predictions
    far more than early ones, so the dashboard should err the same way.
    """
    if predicted_rul >= healthy_thresh:
        return "Healthy"
    elif predicted_rul >= warning_thresh:
        return "Degrading"
    else:
        return "Critical"


if __name__ == "__main__":
    from data_loader import load_subset

    bundle = load_model_bundle("../models/xgb_FD001.joblib")
    _, test_raw = load_subset("../data", "FD001", cap_rul=130)
    result = prepare_and_predict(bundle, test_raw)
    result["status"] = result["predicted_RUL"].apply(health_status)
    print(result[["unit_number", "time_cycles", "predicted_RUL", "status"]].head(10))
