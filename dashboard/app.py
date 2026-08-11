"""
Predictive Maintenance Dashboard -- NASA C-MAPSS Turbofan RUL prediction.

Run with: streamlit run app.py
"""
import sys
from pathlib import Path

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

sys.path.append(str(Path(__file__).resolve().parent))
sys.path.append(str(Path(__file__).resolve().parent.parent / "src"))

from utils import (
    SUBSETS, load_model, load_metrics, load_test_data, score_fleet,
    score_engine_trajectory, health_status, STATUS_COLORS,
)
from data_loader import SENSOR_COLS

st.set_page_config(
    page_title="Predictive Maintenance Dashboard",
    page_icon="✈️",
    layout="wide",
)

# ---------------------------------------------------------------- sidebar ---
st.sidebar.title("✈️ Predictive Maintenance")
st.sidebar.caption("NASA C-MAPSS Turbofan Engine RUL Prediction")

subset = st.sidebar.selectbox("Dataset (FD001-FD004)", SUBSETS, index=0)
model_type = st.sidebar.selectbox("Model", ["xgb", "rf"], format_func=lambda x: {"xgb": "XGBoost", "rf": "Random Forest"}[x])
page = st.sidebar.radio(
    "Page",
    ["Live Engine Monitor", "Fleet Overview", "Model Explainability", "Performance Metrics"],
)

st.sidebar.markdown("---")
st.sidebar.markdown(
    """
**About this dataset**
FD001/FD003 run at a single operating condition; FD002/FD004 run across six.
FD003/FD004 include a second fault mode (fan degradation, in addition to
HPC degradation). RUL is piecewise-capped at 130 cycles.
"""
)

bundle = load_model(subset, model_type)

#   PAGE 1
if page == "Live Engine Monitor":
    st.title("🔧 Live Engine Monitor")
    st.caption(f"Dataset: {subset} · Model: {model_type.upper()}")

    test = load_test_data(subset)
    units = sorted(test["unit_number"].unique())
    col_a, col_b = st.columns([1, 3])
    with col_a:
        unit = st.selectbox("Select engine", units)

    engine_data = test[test["unit_number"] == unit].sort_values("time_cycles")
    max_cycle = int(engine_data["time_cycles"].max())
    min_cycle = int(engine_data["time_cycles"].min())

    cycle = st.slider(
        "Simulate cycles progressing →", min_value=min_cycle, max_value=max_cycle,
        value=max_cycle, help="Drag to see how the RUL prediction would have updated in real time as this engine accumulated cycles.",
    )

    traj = score_engine_trajectory(subset, unit, model_type, up_to_cycle=cycle)
    current = traj.iloc[-1]
    status = current["status"]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Current cycle", f"{cycle} / {max_cycle}")
    m2.metric("Predicted RUL", f"{current['predicted_RUL']:.0f} cycles")
    m3.metric("Health status", status)
    m4.metric("Model", model_type.upper())

    color = STATUS_COLORS[status]
    st.markdown(
        f"""<div style="padding:12px;border-radius:8px;background-color:{color}22;
        border:1px solid {color};color:{color};font-weight:600;">
        Status: {status}
        {"— healthy operating range" if status=="Healthy" else "— schedule inspection soon" if status=="Degrading" else "— schedule maintenance immediately"}
        </div>""",
        unsafe_allow_html=True,
    )

    st.markdown("### RUL prediction over time (this engine)")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=traj["time_cycles"], y=traj["predicted_RUL"], name="Predicted RUL", line=dict(color="royalblue", width=3)))
    fig.add_hline(y=60, line_dash="dot", line_color="#2ecc71", annotation_text="Healthy threshold")
    fig.add_hline(y=25, line_dash="dot", line_color="#e74c3c", annotation_text="Critical threshold")
    fig.update_layout(height=350, xaxis_title="Cycle", yaxis_title="Predicted RUL")
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Sensor readings up to current cycle")
    informative = [c for c in SENSOR_COLS if c not in bundle["dead_sensors"]]
    default_sensors = informative[:4]
    chosen = st.multiselect("Sensors to display", informative, default=default_sensors)
    if chosen:
        raw_engine = engine_data[engine_data["time_cycles"] <= cycle]
        fig2 = px.line(raw_engine, x="time_cycles", y=chosen, labels={"time_cycles": "Cycle", "value": "Reading"})
        fig2.update_layout(height=350, legend_title="Sensor")
        st.plotly_chart(fig2, use_container_width=True)

#   PAGE 2
elif page == "Fleet Overview":
    st.title("🛩️ Fleet Overview")
    st.caption(f"Dataset: {subset} · Model: {model_type.upper()} · {len(load_test_data(subset)['unit_number'].unique())} engines")

    fleet = score_fleet(subset, model_type)

    status_filter = st.multiselect("Filter by status", ["Healthy", "Degrading", "Critical"], default=["Healthy", "Degrading", "Critical"])
    filtered = fleet[fleet["status"].isin(status_filter)]

    c1, c2, c3 = st.columns(3)
    c1.metric("Healthy", int((fleet["status"] == "Healthy").sum()))
    c2.metric("Degrading", int((fleet["status"] == "Degrading").sum()))
    c3.metric("Critical", int((fleet["status"] == "Critical").sum()))

    fig = px.scatter(
        filtered, x="unit_number", y="predicted_RUL", color="status",
        color_discrete_map=STATUS_COLORS,
        title="Fleet-wide predicted RUL by engine",
        labels={"unit_number": "Engine", "predicted_RUL": "Predicted RUL (cycles)"},
        hover_data=["time_cycles", "actual_RUL"],
    )
    fig.update_layout(height=450)
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Engines needing immediate attention")
    critical = filtered[filtered["status"] == "Critical"].sort_values("predicted_RUL")
    if len(critical):
        st.dataframe(
            critical[["unit_number", "time_cycles", "predicted_RUL", "actual_RUL", "status"]]
            .rename(columns={"unit_number": "Engine", "time_cycles": "Cycles observed",
                              "predicted_RUL": "Predicted RUL", "actual_RUL": "Actual RUL"}),
            use_container_width=True, hide_index=True,
        )
    else:
        st.info("No engines currently flagged Critical under the selected filters.")

#   PAGE 3
elif page == "Model Explainability":
    st.title("🔍 Model Explainability")
    st.caption(f"Dataset: {subset} · Model: {model_type.upper()}")

    if model_type != "xgb":
        st.warning("SHAP explanations are shown for the XGBoost model. Switch the model selector to XGBoost for this page.")

    fleet = score_fleet(subset, "xgb")
    xgb_bundle = load_model(subset, "xgb")
    model = xgb_bundle["model"]
    feature_cols = xgb_bundle["feature_cols"]

    st.markdown("### Global feature importance")
    importances = pd.Series(model.feature_importances_, index=feature_cols).sort_values(ascending=False).head(15)
    fig = px.bar(importances[::-1], orientation="h", labels={"value": "Importance (gain)", "index": "Feature"})
    fig.update_layout(height=500, showlegend=False)
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Explain a single engine's prediction")
    unit = st.selectbox("Engine", sorted(fleet["unit_number"].unique()), key="shap_unit")
    row = fleet[fleet["unit_number"] == unit].iloc[0]

    try:
        import shap
        test = load_test_data(subset)
        from features import drop_dead_sensors, build_feature_set
        df = drop_dead_sensors(test[test["unit_number"] == unit], xgb_bundle["dead_sensors"])
        feat, _, _ = build_feature_set(df, xgb_bundle["sensor_cols"], fitted_kmeans=xgb_bundle["kmeans"], norm_stats=xgb_bundle["norm_stats"])
        last_row = feat.sort_values("time_cycles").tail(1)
        X_row = last_row[feature_cols]

        explainer = shap.TreeExplainer(model)
        shap_vals = explainer.shap_values(X_row)[0]
        contrib = pd.Series(shap_vals, index=feature_cols).sort_values(key=abs, ascending=False).head(10)

        fig2 = go.Figure(go.Bar(
            x=contrib.values, y=contrib.index, orientation="h",
            marker_color=["crimson" if v < 0 else "seagreen" for v in contrib.values],
        ))
        fig2.update_layout(
            title=f"Top 10 SHAP contributions — Engine {unit} (predicted RUL: {row['predicted_RUL']:.0f})",
            xaxis_title="Contribution to predicted RUL (cycles)", height=450,
        )
        st.plotly_chart(fig2, use_container_width=True)
    except Exception as e:
        st.error(f"Could not compute SHAP values: {e}")

    st.markdown("### What-if simulator")
    st.caption("Adjust the top engineered features below and see how the predicted RUL responds. Values are in the model's normalized feature space.")
    top_features = importances.head(5).index.tolist()
    base_row = X_row.iloc[0].copy() if "X_row" in dir() else pd.Series(0, index=feature_cols)

    sliders = {}
    cols = st.columns(len(top_features))
    for i, feat_name in enumerate(top_features):
        base_val = float(base_row[feat_name]) if feat_name in base_row.index else 0.0
        with cols[i]:
            sliders[feat_name] = st.slider(
                feat_name, min_value=base_val - 3 * abs(base_val + 1), max_value=base_val + 3 * abs(base_val + 1),
                value=base_val, key=f"whatif_{feat_name}",
            )

    if st.button("Predict with adjusted values"):
        modified = base_row.copy()
        for k, v in sliders.items():
            modified[k] = v
        new_pred = model.predict(pd.DataFrame([modified])[feature_cols])[0]
        st.success(f"Adjusted predicted RUL: **{new_pred:.1f} cycles** (original: {row['predicted_RUL']:.1f})")

#   PAGE 4
elif page == "Performance Metrics":
    st.title("📊 Performance Metrics")

    metrics = load_metrics()
    rows = []
    for ds, m in metrics.items():
        for mtype, vals in m.items():
            rows.append({"dataset": ds, "model": mtype, **vals})
    results_df = pd.DataFrame(rows)

    st.markdown("### RMSE by dataset and model")
    fig = px.bar(results_df, x="dataset", y="rmse", color="model", barmode="group",
                 labels={"rmse": "RMSE (cycles)"})
    fig.update_layout(height=400)
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("### NASA PHM08 score by dataset and model")
    st.caption("Asymmetric penalty: late predictions (predicting more life than remains) cost far more than early ones. Lower is better.")
    fig2 = px.bar(results_df, x="dataset", y="nasa_score", color="model", barmode="group")
    fig2.update_layout(height=400)
    st.plotly_chart(fig2, use_container_width=True)

    st.markdown(f"### Residual analysis — {subset} / {model_type.upper()}")
    fleet = score_fleet(subset, model_type)
    fleet["residual"] = fleet["actual_RUL"] - fleet["predicted_RUL"]

    c1, c2 = st.columns(2)
    with c1:
        fig3 = px.scatter(fleet, x="predicted_RUL", y="residual", labels={"predicted_RUL": "Predicted RUL", "residual": "Residual (actual - predicted)"})
        fig3.add_hline(y=0, line_dash="dash", line_color="gray")
        fig3.update_layout(height=380, title="Residuals vs predicted RUL")
        st.plotly_chart(fig3, use_container_width=True)

    with c2:
        diff = fleet["predicted_RUL"] - fleet["actual_RUL"]
        category = np.where(diff < -5, "Early (>5 cycles)", np.where(diff > 5, "Late (>5 cycles)", "On-time (±5 cycles)"))
        cat_counts = pd.Series(category).value_counts()
        fig4 = px.pie(values=cat_counts.values, names=cat_counts.index, title="Prediction timing breakdown")
        fig4.update_layout(height=380)
        st.plotly_chart(fig4, use_container_width=True)

    st.markdown("### Raw metrics table")
    st.dataframe(results_df.round(2), use_container_width=True, hide_index=True)
