"""shared data/model loading helpers, cached for Streamlit."""
import sys
import json
from pathlib import Path

import streamlit as st
import pandas as pd
import numpy as np
import joblib

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
sys.path.append(str(SRC_DIR))

from data_loader import load_subset, SENSOR_COLS  # noqa: E402
from features import drop_dead_sensors, build_feature_set  # noqa: E402

SUBSETS = ["FD001", "FD002", "FD003", "FD004"]


@st.cache_resource
def load_model(subset: str, model_type: str = "xgb"):
    path = MODELS_DIR / f"{model_type}_{subset}.joblib"
    return joblib.load(path)


@st.cache_data
def load_metrics():
    with open(MODELS_DIR / "metrics.json") as f:
        return json.load(f)


@st.cache_data
def load_test_data(subset: str):
    _, test = load_subset(str(DATA_DIR), subset, cap_rul=130)
    return test


@st.cache_data
def load_train_data(subset: str):
    train, _ = load_subset(str(DATA_DIR), subset, cap_rul=130)
    return train


@st.cache_data
def score_fleet(subset: str, model_type: str = "xgb"):
    """Returns one row per test engine with predicted RUL + status, for the fleet views."""
    bundle = load_model(subset, model_type)
    test = load_test_data(subset)

    df = drop_dead_sensors(test, bundle["dead_sensors"])
    sensor_cols = bundle["sensor_cols"]
    feat, _, _ = build_feature_set(
        df, sensor_cols, fitted_kmeans=bundle["kmeans"], norm_stats=bundle["norm_stats"]
    )
    last = feat.sort_values("time_cycles").groupby("unit_number").tail(1).copy()
    X = last[bundle["feature_cols"]]
    last["predicted_RUL"] = bundle["model"].predict(X)
    last["actual_RUL"] = last["RUL"]
    last["status"] = last["predicted_RUL"].apply(health_status)
    return last.reset_index(drop=True)


@st.cache_data
def score_engine_trajectory(subset: str, unit_number: int, model_type: str = "xgb", up_to_cycle: int = None):
    """
    Score ONE engine at every cycle up to `up_to_cycle` (or all observed cycles),
    simulating "RUL prediction updating as cycles progress" for the live monitor.
    """
    bundle = load_model(subset, model_type)
    test = load_test_data(subset)
    engine_df = test[test["unit_number"] == unit_number].sort_values("time_cycles")
    if up_to_cycle is not None:
        engine_df = engine_df[engine_df["time_cycles"] <= up_to_cycle]

    df = drop_dead_sensors(engine_df, bundle["dead_sensors"])
    sensor_cols = bundle["sensor_cols"]
    feat, _, _ = build_feature_set(
        df, sensor_cols, fitted_kmeans=bundle["kmeans"], norm_stats=bundle["norm_stats"]
    )
    X = feat[bundle["feature_cols"]]
    feat = feat.copy()
    feat["predicted_RUL"] = bundle["model"].predict(X)
    feat["status"] = feat["predicted_RUL"].apply(health_status)
    return feat


def health_status(predicted_rul: float, healthy_thresh: float = 60, warning_thresh: float = 25) -> str:
    """Traffic-light health status. Thresholds skew conservative (flag earlier
    rather than later), matching the asymmetric NASA scoring function used in
    evaluation: a late prediction is far costlier than an early one."""
    if predicted_rul >= healthy_thresh:
        return "Healthy"
    elif predicted_rul >= warning_thresh:
        return "Degrading"
    else:
        return "Critical"


STATUS_COLORS = {"Healthy": "#2ecc71", "Degrading": "#f1c40f", "Critical": "#e74c3c"}
