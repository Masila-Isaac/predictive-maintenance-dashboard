"""
data_loader.py
Loads NASA C-MAPSS turbofan degradation data (FD001-FD004) and attaches
Remaining Useful Life (RUL) labels.

Column layout (26 cols, space-delimited, no header):
  unit_number, time_cycles, op_setting_1..3, sensor_1..21
"""

import pandas as pd
from pathlib import Path

INDEX_COLS = ["unit_number", "time_cycles"]
SETTING_COLS = ["op_setting_1", "op_setting_2", "op_setting_3"]
SENSOR_COLS = [f"sensor_{i}" for i in range(1, 22)]
ALL_COLS = INDEX_COLS + SETTING_COLS + SENSOR_COLS

DEFAULT_RUL_CAP = 130  # piecewise-linear RUL cap (standard practice for C-MAPSS)


def _read_raw(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep=r"\s+", header=None)
    df = df.iloc[:, : len(ALL_COLS)]  # drop trailing NaN cols from double spaces
    df.columns = ALL_COLS
    return df


def load_subset(data_dir: str, subset: str, cap_rul: int = DEFAULT_RUL_CAP):
    """
    Load one FD00X subset. Returns (train_df, test_df) each with a 'RUL' column,
    plus a 'dataset' column identifying the subset.

    Train RUL: computed as (max_cycle_for_unit - current_cycle), then capped.
    Test RUL: last cycle per unit + provided RUL_FD00X.txt ground truth, then capped.
    """
    data_dir = Path(data_dir)

    train = _read_raw(data_dir / f"train_{subset}.txt")
    test = _read_raw(data_dir / f"test_{subset}.txt")
    rul_test = pd.read_csv(data_dir / f"RUL_{subset}.txt", header=None, names=["RUL"])

    # --- Train RUL: run-to-failure, so RUL = max_cycle - current_cycle ---
    max_cycles = train.groupby("unit_number")["time_cycles"].max().rename("max_cycle")
    train = train.merge(max_cycles, on="unit_number", how="left")
    train["RUL"] = train["max_cycle"] - train["time_cycles"]
    train.drop(columns=["max_cycle"], inplace=True)
    if cap_rul is not None:
        train["RUL"] = train["RUL"].clip(upper=cap_rul)

    # --- Test RUL: last observed cycle + ground-truth remaining life ---
    rul_test = rul_test.copy()
    rul_test["unit_number"] = rul_test.index + 1
    test_max = test.groupby("unit_number")["time_cycles"].max().rename("max_cycle").reset_index()
    test_max = test_max.merge(rul_test, on="unit_number", how="left")
    test = test.merge(test_max[["unit_number", "max_cycle", "RUL"]], on="unit_number", how="left")
    # RUL at any given row in test = RUL_at_last_cycle + (max_cycle - current_cycle)
    test["RUL"] = test["RUL"] + (test["max_cycle"] - test["time_cycles"])
    test.drop(columns=["max_cycle"], inplace=True)
    if cap_rul is not None:
        test["RUL"] = test["RUL"].clip(upper=cap_rul)

    train["dataset"] = subset
    test["dataset"] = subset
    return train, test


def load_all(data_dir: str, subsets=("FD001", "FD002", "FD003", "FD004"), cap_rul: int = DEFAULT_RUL_CAP):
    """Load and concatenate all requested subsets. Returns (train_df, test_df)."""
    train_frames, test_frames = [], []
    for s in subsets:
        tr, te = load_subset(data_dir, s, cap_rul=cap_rul)
        train_frames.append(tr)
        test_frames.append(te)
    train_df = pd.concat(train_frames, ignore_index=True)
    test_df = pd.concat(test_frames, ignore_index=True)
    return train_df, test_df


def find_dead_sensors(df: pd.DataFrame, tol: float = 1e-6):
    """Return sensor columns with ~zero variance (uninformative / constant)."""
    stds = df[SENSOR_COLS].std()
    return stds[stds <= tol].index.tolist()


if __name__ == "__main__":
    train_df, test_df = load_all("../data")
    print("Train shape:", train_df.shape)
    print("Test shape:", test_df.shape)
    print("Dead sensors:", find_dead_sensors(train_df))
