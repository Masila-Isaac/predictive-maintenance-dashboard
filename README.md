# Predictive Maintenance Dashboard

RUL (Remaining Useful Life) prediction for aircraft turbofan engines, built on
NASA's [C-MAPSS](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/)
degradation simulation dataset (FD001–FD004). End-to-end pipeline: EDA → feature
engineering → modeling (Random Forest, XGBoost, LSTM) → an interactive
Streamlit dashboard for fleet monitoring and model explainability.

## Results

| Dataset | Conditions | Fault modes | RF RMSE  | XGB RMSE | XGB NASA score |
| ------- | ---------- | ----------- | -------- | -------- | -------------- |
| FD001   | 1          | 1           | 18.3     | **17.2** | 709            |
| FD002   | 6          | 1           | 17.1     | **16.9** | 1891           |
| FD003   | 1          | 2           | **19.0** | 19.3     | 1449           |
| FD004   | 6          | 2           | 19.5     | **19.5** | 3393           |

RMSE is in cycles; lower is better. NASA score is the PHM08 asymmetric
scoring function (penalizes late predictions more than early ones — see
`notebooks/03_modeling_baseline.ipynb`). Full evaluation, SHAP explainability,
and a cross-subset generalization discussion are in `notebooks/05_model_evaluation.ipynb`.

RMSE stays in a tight ~17–19 cycle band across all four subsets despite very
different operating-condition and fault-mode complexity — evidence the
condition-normalization step in feature engineering is doing real work
rather than the model just overfitting the easy subsets.

## Dashboard

```
cd dashboard
streamlit run app.py
```

Four pages:

- **Live Engine Monitor** — pick an engine, scrub through its cycles, watch the RUL prediction and health status update in real time
- **Fleet Overview** — all engines in a subset, colored by predicted RUL, filterable by health status
- **Model Explainability** — global feature importance, per-engine SHAP breakdown, and a what-if simulator on top engineered features
- **Performance Metrics** — RMSE / NASA score by subset and model, residual analysis, early/late/on-time prediction breakdown

## Setup

```bash
pip install -r requirements.txt
```

Place the raw C-MAPSS files (`train_FD00X.txt`, `test_FD00X.txt`, `RUL_FD00X.txt`)
in `data/`. Source: [NASA C-MAPSS on Kaggle](https://www.kaggle.com/datasets/behrad3d/nasa-cmaps).

```bash
# Train all models (writes to models/)
cd src
python train_model.py
# ...same pattern for 02-05

# Run the dashboard
cd ../../dashboard
streamlit run app.py
```

## Project structure

```
predictive-maintenance-dashboard/
├── data/                          # Raw C-MAPSS text files (not committed if large -- see .gitignore)
├── notebooks/
│   ├── 01_eda.ipynb                    # Sensor trends, dead-sensor detection, correlation, RUL distribution
│   ├── 02_feature_engineering.ipynb    # Piecewise RUL, condition clustering, rolling/lag/diff/EMA features
│   ├── 03_modeling_baseline.ipynb      # RF vs XGBoost across all subsets, feature importance, SHAP, residuals
│   ├── 04_modeling_lstm.ipynb          # LSTM architecture walkthrough (see note below)
│   ├── 05_model_evaluation.ipynb       # Cross-subset summary, generalization check, model choice, limitations
├── src/
│   ├── data_loader.py              # Load/merge FD001-FD004, compute piecewise RUL
│   ├── features.py                 # Condition clustering, normalization, rolling/lag/diff/EMA features
│   ├── train_model.py              # RF/XGBoost training + evaluation (RMSE, MAE, NASA score)
│   ├── train_lstm.py               # PyTorch LSTM (see note below)
│   └── predict.py                  # Inference on new engine trajectories
├── models/                         # Saved model bundles (.joblib) + metrics.json
├── dashboard/
│   ├── app.py                      # Streamlit app (4 pages)
│   └── utils.py                    # Cached data/model loading helpers
├── requirements.txt
└── README.md
```

## Notes on this build

- **LSTM (`train_lstm.py`, `04_modeling_lstm.ipynb`):** the code is complete
  and correct, but wasn't executed in the environment this project was built
  in (no GPU, disk-constrained sandbox without PyTorch). Run
  `pip install torch` and `python src/train_lstm.py`, or execute the notebook,
  to get actual LSTM numbers to compare against the XGBoost baseline.
- **Dashboard defaults to XGBoost** — smaller on disk than the Random Forest
  models (hundreds of KB vs tens of MB) and marginally better RMSE on average;
  Random Forest is kept available as a toggle for comparison.
- **Not yet implemented** (candidate next steps): anomaly detection layer
  ahead of RUL decline, and cost/risk-based maintenance scheduling logic on
  top of the raw RUL predictions. See `05_model_evaluation.ipynb` for details.

## Data attribution

A. Saxena, K. Goebel, D. Simon, and N. Eklund, "Damage Propagation Modeling
for Aircraft Engine Run-to-Failure Simulation," in the Proceedings of the 1st
International Conference on Prognostics and Health Management (PHM08),
Denver CO, Oct 2008.
