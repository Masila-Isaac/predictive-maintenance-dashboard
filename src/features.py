"""
features.py
Feature engineering for C-MAPSS RUL prediction:
  - rolling window statistics (mean/std/min/max) per engine
  - lag features
  - rate-of-change (first difference)
  - operating-condition clustering (for FD002/FD004, which have 6 conditions)
  - dead-sensor removal
"""

import pandas as pd
import numpy as np
from sklearn.cluster import KMeans

from data_loader import SENSOR_COLS, SETTING_COLS


def drop_dead_sensors(df: pd.DataFrame, dead_sensors: list) -> pd.DataFrame:
    keep = [c for c in df.columns if c not in dead_sensors]
    return df[keep].copy()


def detect_n_conditions(df: pd.DataFrame, max_clusters: int = 6) -> int:
    """
    FD002/FD004 operate under 6 distinct regimes; FD001/FD003 run at a single
    condition with only sensor noise on the settings columns. Forcing 6
    clusters onto near-constant settings would create tiny, near-empty
    clusters and blow up per-cluster z-score normalization with noise, so we
    detect the real number of regimes from the data instead of assuming it.
    """
    rounded = df[SETTING_COLS].round(1)
    n_unique = len(rounded.drop_duplicates())
    return min(max_clusters, max(1, n_unique))


def add_condition_cluster(df: pd.DataFrame, n_clusters: int = None, fitted_kmeans: KMeans = None):
    """
    Clusters rows by operating condition (the 3 operational settings) so sensors
    can later be normalized *within* each regime, separating condition-driven
    variance from degradation-driven variance. Auto-detects whether the subset
    is single-condition (FD001/FD003) or six-condition (FD002/FD004).

    Returns (df_with_cluster_col, fitted_kmeans) so the same fit can be reused
    on train and test.
    """
    df = df.copy()
    X = df[SETTING_COLS].values
    if fitted_kmeans is None:
        if n_clusters is None:
            n_clusters = detect_n_conditions(df)
        if n_clusters <= 1:
            df["condition_cluster"] = 0
            return df, None
        fitted_kmeans = KMeans(n_clusters=n_clusters, n_init=10, random_state=42)
        fitted_kmeans.fit(X)
    if fitted_kmeans is None:
        df["condition_cluster"] = 0
    else:
        df["condition_cluster"] = fitted_kmeans.predict(X)
    return df, fitted_kmeans


def fit_condition_norm_stats(df: pd.DataFrame, sensor_cols: list) -> pd.DataFrame:
    """Compute per-condition-cluster mean/std on TRAINING data only."""
    stats = df.groupby("condition_cluster")[sensor_cols].agg(["mean", "std"])
    return stats


def normalize_by_condition(df: pd.DataFrame, sensor_cols: list, norm_stats: pd.DataFrame = None):
    """
    Z-score normalize each sensor within its own condition_cluster group,
    using stats FIT ON TRAIN and reused on test (never fit test on itself --
    that would leak test-set distribution info and shift features relative to
    what the model was trained on).
    """
    df = df.copy()
    if norm_stats is None:
        norm_stats = fit_condition_norm_stats(df, sensor_cols)

    mean_map = norm_stats.xs("mean", axis=1, level=1)
    std_map = norm_stats.xs("std", axis=1, level=1).replace(0, 1e-6).fillna(1e-6)

    mean_aligned = df["condition_cluster"].map(mean_map.to_dict("index")).apply(pd.Series)
    std_aligned = df["condition_cluster"].map(std_map.to_dict("index")).apply(pd.Series)
    mean_aligned.columns = sensor_cols
    std_aligned.columns = sensor_cols
    mean_aligned.index = df.index
    std_aligned.index = df.index

    df[sensor_cols] = (df[sensor_cols] - mean_aligned) / std_aligned
    return df, norm_stats


def add_rolling_features(df: pd.DataFrame, sensor_cols: list, windows=(5, 10, 20)):
    """Rolling mean/std/min/max per engine (unit_number), causal (no look-ahead)."""
    df = df.sort_values(["unit_number", "time_cycles"]).copy()
    grouped = df.groupby("unit_number")

    new_cols = {}
    for w in windows:
        roll = grouped[sensor_cols].rolling(window=w, min_periods=1)
        new_cols[f"__mean_{w}"] = roll.mean().reset_index(level=0, drop=True)
        new_cols[f"__std_{w}"] = roll.std().reset_index(level=0, drop=True).fillna(0)
        new_cols[f"__min_{w}"] = roll.min().reset_index(level=0, drop=True)
        new_cols[f"__max_{w}"] = roll.max().reset_index(level=0, drop=True)

    for w in windows:
        for stat, frame in [("mean", new_cols[f"__mean_{w}"]),
                             ("std", new_cols[f"__std_{w}"]),
                             ("min", new_cols[f"__min_{w}"]),
                             ("max", new_cols[f"__max_{w}"])]:
            frame = frame.copy()
            frame.columns = [f"{c}_roll{w}_{stat}" for c in frame.columns]
            df = pd.concat([df, frame], axis=1)

    return df


def add_lag_features(df: pd.DataFrame, sensor_cols: list, lags=(1, 2, 3, 5)):
    df = df.sort_values(["unit_number", "time_cycles"]).copy()
    grouped = df.groupby("unit_number")
    for lag in lags:
        lagged = grouped[sensor_cols].shift(lag)
        lagged.columns = [f"{c}_lag{lag}" for c in lagged.columns]
        # backfill so early cycles (no lag available yet) don't create NaNs
        lagged = grouped.apply(lambda g: g).reset_index(drop=True) if False else lagged
        df = pd.concat([df, lagged], axis=1)
    df[[f"{c}_lag{lag}" for lag in lags for c in sensor_cols]] = (
        df[[f"{c}_lag{lag}" for lag in lags for c in sensor_cols]]
        .groupby(df["unit_number"])
        .bfill()
    )
    return df


def add_rate_of_change(df: pd.DataFrame, sensor_cols: list):
    df = df.sort_values(["unit_number", "time_cycles"]).copy()
    grouped = df.groupby("unit_number")
    diffs = grouped[sensor_cols].diff().fillna(0)
    diffs.columns = [f"{c}_diff1" for c in diffs.columns]
    return pd.concat([df, diffs], axis=1)


def add_exponential_moving_average(df: pd.DataFrame, sensor_cols: list, span: int = 10):
    df = df.sort_values(["unit_number", "time_cycles"]).copy()
    ema = df.groupby("unit_number")[sensor_cols].apply(lambda g: g.ewm(span=span).mean())
    ema = ema.reset_index(level=0, drop=True)
    ema.columns = [f"{c}_ema{span}" for c in ema.columns]
    return pd.concat([df, ema], axis=1)


def build_feature_set(df: pd.DataFrame, sensor_cols: list, fitted_kmeans: KMeans = None,
                       norm_stats: pd.DataFrame = None,
                       windows=(10, 20), lags=(1, 3), ema_span=10):
    """
    Full pipeline: condition clustering -> normalization -> rolling/lag/diff/ema features.
    Pass `fitted_kmeans` and `norm_stats` from a prior call on the TRAIN set when
    processing the TEST set, so both use train-fit statistics (no test leakage,
    no train/test distribution mismatch).
    """
    df, fitted_kmeans = add_condition_cluster(df, fitted_kmeans=fitted_kmeans)
    df, norm_stats = normalize_by_condition(df, sensor_cols, norm_stats=norm_stats)
    df = add_rolling_features(df, sensor_cols, windows=windows)
    df = add_lag_features(df, sensor_cols, lags=lags)
    df = add_rate_of_change(df, sensor_cols)
    df = add_exponential_moving_average(df, sensor_cols, span=ema_span)
    return df, fitted_kmeans, norm_stats


if __name__ == "__main__":
    from data_loader import load_subset, find_dead_sensors

    train, test = load_subset("../data", "FD001")
    dead = find_dead_sensors(train)
    train = drop_dead_sensors(train, dead)
    test = drop_dead_sensors(test, dead)
    sensor_cols = [c for c in SENSOR_COLS if c not in dead]

    train_feat, kmeans, norm_stats = build_feature_set(train, sensor_cols)
    test_feat, _, _ = build_feature_set(test, sensor_cols, fitted_kmeans=kmeans, norm_stats=norm_stats)

    print("Train feature shape:", train_feat.shape)
    print("Test feature shape :", test_feat.shape)
