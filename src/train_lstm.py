"""
train_lstm.py
Sequence-based RUL prediction using an LSTM, as an alternative to the
tree-based baselines in train_model.py.

Why LSTM here: tree models see each cycle as an independent feature vector
(even with hand-crafted rolling/lag features). An LSTM instead consumes a
window of raw sensor readings as a *sequence* and learns temporal dependencies
directly, without the modeler pre-specifying window sizes.

Requires: pip install torch  (not installed in this build environment due to
disk constraints -- this module is written to be run in your own environment;
see notebooks/04_modeling_lstm.ipynb for the walkthrough and expected results)
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from data_loader import load_subset, find_dead_sensors
from features import drop_dead_sensors, add_condition_cluster, normalize_by_condition


SEQUENCE_LENGTH = 30  # cycles of history fed to the LSTM per sample


class CMAPSSSequenceDataset(Dataset):
    """
    Builds fixed-length sliding-window sequences per engine.
    For engines shorter than SEQUENCE_LENGTH, left-pads with the first
    observed cycle (repeats it) so every sample has equal length -- padding
    with zeros would look like a sensor failure, which is a different signal
    than "not enough history yet".
    """

    def __init__(self, df: pd.DataFrame, sensor_cols: list, seq_len: int = SEQUENCE_LENGTH):
        self.seq_len = seq_len
        self.sensor_cols = sensor_cols
        self.samples = []  # list of (unit, end_cycle_idx)
        self.by_unit = {u: g.sort_values("time_cycles").reset_index(drop=True)
                         for u, g in df.groupby("unit_number")}
        for unit, g in self.by_unit.items():
            for end_idx in range(len(g)):
                self.samples.append((unit, end_idx))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        unit, end_idx = self.samples[idx]
        g = self.by_unit[unit]
        start_idx = end_idx - self.seq_len + 1

        window = g.iloc[max(0, start_idx): end_idx + 1][self.sensor_cols].values
        if start_idx < 0:
            pad = np.repeat(window[:1], -start_idx, axis=0)
            window = np.vstack([pad, window])

        rul = g.iloc[end_idx]["RUL"]
        return (
            torch.tensor(window, dtype=torch.float32),
            torch.tensor(rul, dtype=torch.float32),
        )


class RULLSTM(nn.Module):
    """
    2-layer LSTM -> dropout -> fully-connected head.
    Input:  (batch, seq_len, n_sensors)
    Output: (batch,) predicted RUL
    """

    def __init__(self, n_features: int, hidden_size: int = 64, num_layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=n_features, hidden_size=hidden_size, num_layers=num_layers,
            batch_first=True, dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        out, (h_n, _) = self.lstm(x)
        last_hidden = h_n[-1]  # final layer's hidden state, shape (batch, hidden_size)
        return self.head(last_hidden).squeeze(-1)


def train_lstm(train_df, sensor_cols, seq_len=SEQUENCE_LENGTH, epochs=15, batch_size=128,
               hidden_size=64, lr=1e-3, device="cpu"):
    dataset = CMAPSSSequenceDataset(train_df, sensor_cols, seq_len)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model = RULLSTM(n_features=len(sensor_cols), hidden_size=hidden_size).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    history = []
    model.train()
    for epoch in range(epochs):
        epoch_loss = 0.0
        for X_batch, y_batch in loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            pred = model(X_batch)
            loss = loss_fn(pred, y_batch)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * X_batch.size(0)
        epoch_loss /= len(dataset)
        history.append(epoch_loss)
        print(f"Epoch {epoch + 1}/{epochs} - MSE loss: {epoch_loss:.2f} (RMSE ~{epoch_loss ** 0.5:.2f})")

    return model, history


@torch.no_grad()
def evaluate_lstm(model, test_df, sensor_cols, seq_len=SEQUENCE_LENGTH, device="cpu"):
    """Evaluate on the LAST cycle of each test engine only (standard C-MAPSS protocol)."""
    model.eval()
    preds, actuals = [], []
    for unit, g in test_df.groupby("unit_number"):
        g = g.sort_values("time_cycles").reset_index(drop=True)
        window = g[sensor_cols].values[-seq_len:]
        if len(window) < seq_len:
            pad = np.repeat(window[:1], seq_len - len(window), axis=0)
            window = np.vstack([pad, window])
        x = torch.tensor(window, dtype=torch.float32).unsqueeze(0).to(device)
        pred = model(x).item()
        preds.append(pred)
        actuals.append(g["RUL"].iloc[-1])
    return np.array(preds), np.array(actuals)


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    subset = "FD001"

    train, test = load_subset("../data", subset, cap_rul=130)
    dead = find_dead_sensors(train)
    train = drop_dead_sensors(train, dead)
    test = drop_dead_sensors(test, dead)
    from data_loader import SENSOR_COLS
    sensor_cols = [c for c in SENSOR_COLS if c not in dead]

    train, kmeans = add_condition_cluster(train)
    train, norm_stats = normalize_by_condition(train, sensor_cols)
    test, _ = add_condition_cluster(test, fitted_kmeans=kmeans)
    test, _ = normalize_by_condition(test, sensor_cols, norm_stats=norm_stats)

    model, history = train_lstm(train, sensor_cols, epochs=15, device=device)
    preds, actuals = evaluate_lstm(model, test, sensor_cols, device=device)

    rmse = float(np.sqrt(np.mean((preds - actuals) ** 2)))
    print(f"\nFinal test RMSE ({subset}): {rmse:.2f}")

    torch.save(model.state_dict(), f"../models/lstm_{subset}.pt")
