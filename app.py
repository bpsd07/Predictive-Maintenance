"""Streamlit dashboard for monitoring equipment failure risk."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from train_model import SENSOR_COLUMNS, engineer_features

DATA_PATH = Path("sensor_data.csv")
MODEL_PATH = Path("models/predictive_maintenance_model.joblib")
METRICS_PATH = Path("models/metrics.json")
RISK_LABELS = {
    "Healthy": "Healthy",
    "Warning – Schedule Inspection": "Warning",
    "Critical – Immediate Maintenance": "Critical",
}


def classify_risk(probabilities: pd.Series | np.ndarray) -> np.ndarray:
    """Map probabilities to the dashboard's three maintenance tiers."""
    values = np.asarray(probabilities)
    return np.select(
        [values < 0.3, values <= 0.7],
        ["Healthy", "Warning – Schedule Inspection"],
        default="Critical – Immediate Maintenance",
    )


def sensor_anomalies(
    readings: dict[str, float], importances: dict[str, float]
) -> pd.DataFrame:
    """Return out-of-range readings ordered by their learned feature importance."""
    bounds = {
        "temperature_C": (45, 85, "outside the normal operating range"),
        "vibration_mms": (0, 7, "above the normal vibration range"),
        "pressure_bar": (6, 10, "below the normal pressure range"),
        "rotational_speed_rpm": (1_200, 1_800, "outside the normal speed range"),
        "operating_hours": (0, 9_000, "high cumulative operating hours"),
    }
    anomalies = []
    for feature, (lower, upper, description) in bounds.items():
        value = readings[feature]
        if value < lower or value > upper:
            anomalies.append(
                {
                    "Sensor": feature,
                    "Reading": round(value, 2),
                    "Observation": description,
                    "Feature importance": importances.get(feature, 0.0),
                }
            )
    return pd.DataFrame(anomalies).sort_values(
        "Feature importance", ascending=False
    ) if anomalies else pd.DataFrame()


@st.cache_resource
def load_model() -> dict[str, Any]:
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_metrics() -> dict[str, Any]:
    with METRICS_PATH.open(encoding="utf-8") as metrics_file:
        return json.load(metrics_file)


def apply_theme() -> None:
    st.markdown(
        """
        <style>
        .stApp { background-color: #111820; color: #e6edf3; }
        [data-testid="stMetric"] { background: #1b2835; padding: 1rem; border-radius: 8px; }
        [data-testid="stMetricValue"] { color: #42d6a4; }
        h1, h2, h3 { color: #dce8f2; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_fleet_overview(data: pd.DataFrame, metrics: dict[str, Any]) -> None:
    latest = data.sort_values("timestamp").groupby("machine_id", as_index=False).tail(1)
    latest = latest.copy()
    latest["risk_tier"] = classify_risk(latest["failure_probability"])
    counts = latest["risk_tier"].value_counts()
    columns = st.columns(4)
    columns[0].metric("Total Machines", len(latest))
    columns[1].metric(
        "Critical Risk Count", int(counts.get("Critical – Immediate Maintenance", 0))
    )
    columns[2].metric("Warning Count", int(counts.get("Warning – Schedule Inspection", 0)))
    columns[3].metric("Healthy Count", int(counts.get("Healthy", 0)))

    left, right = st.columns([1, 2])
    with left:
        distribution = (
            latest["risk_tier"].value_counts().rename_axis("Risk tier").reset_index(name="Machines")
        )
        st.plotly_chart(
            px.pie(
                distribution,
                names="Risk tier",
                values="Machines",
                color="Risk tier",
                color_discrete_map={
                    "Healthy": "#42d6a4",
                    "Warning – Schedule Inspection": "#f4b942",
                    "Critical – Immediate Maintenance": "#fa625e",
                },
                hole=0.45,
                title="Fleet risk distribution",
            ),
            use_container_width=True,
        )
    with right:
        risk_filter = st.multiselect(
            "Filter by maintenance status",
            options=list(RISK_LABELS),
            default=list(RISK_LABELS),
        )
        search = st.text_input("Find equipment", placeholder="Machine ID")
        filtered = latest[latest["risk_tier"].isin(risk_filter)]
        if search:
            filtered = filtered[
                filtered["machine_id"].str.contains(search, case=False, na=False)
            ]
        display_columns = [
            "machine_id",
            "timestamp",
            "failure_probability",
            "risk_tier",
            *SENSOR_COLUMNS,
        ]
        st.dataframe(
            filtered[display_columns]
            .rename(
                columns={
                    "machine_id": "Machine",
                    "timestamp": "Last reading",
                    "failure_probability": "Failure risk",
                    "risk_tier": "Maintenance status",
                }
            )
            .sort_values("Failure risk", ascending=False),
            use_container_width=True,
            hide_index=True,
        )
    st.caption(f"Risk tier thresholds: Healthy <30%, Warning 30–70%, Critical >70%. Best model: {metrics['best_model']}.")


def render_simulator(
    model: dict[str, Any], metrics: dict[str, Any], fleet_data: pd.DataFrame
) -> None:
    st.write("Adjust the sensor readings to estimate a machine's current failure risk.")
    machine_ids = sorted(fleet_data["machine_id"].dropna().unique())
    machine_id = st.selectbox("Machine history", machine_ids)
    ranges = {
        "temperature_C": ("Temperature (°C)", 20.0, 120.0, 64.0, 0.5),
        "vibration_mms": ("Vibration (mm/s)", 0.0, 15.0, 3.2, 0.1),
        "pressure_bar": ("Pressure (bar)", 0.0, 12.0, 7.8, 0.1),
        "rotational_speed_rpm": ("Rotational speed (rpm)", 500.0, 2_500.0, 1_500.0, 10.0),
        "operating_hours": ("Operating hours", 0.0, 20_000.0, 5_000.0, 100.0),
    }
    readings: dict[str, float] = {}
    columns = st.columns(len(ranges))
    for column, (feature, (label, minimum, maximum, default, step)) in zip(
        columns, ranges.items()
    ):
        readings[feature] = column.slider(
            label, min_value=minimum, max_value=maximum, value=default, step=step
        )

    row = {
        "machine_id": machine_id,
        "timestamp": datetime.now(),
        **readings,
    }
    history = (
        fleet_data.loc[fleet_data["machine_id"] == machine_id]
        .sort_values("timestamp")
        .tail(4)
    )
    readings_with_history = pd.concat(
        [
            history[["machine_id", "timestamp", *SENSOR_COLUMNS]],
            pd.DataFrame([row]),
        ],
        ignore_index=True,
    )
    features = engineer_features(readings_with_history).tail(1)
    probability = float(
        model["pipeline"].predict_proba(features[model["feature_columns"]])[0, 1]
    )
    tier = str(classify_risk([probability])[0])
    color = {
        "Healthy": "#42d6a4",
        "Warning – Schedule Inspection": "#f4b942",
        "Critical – Immediate Maintenance": "#fa625e",
    }[tier]
    st.markdown(
        f'<div style="background:#1b2835;border-left:6px solid {color};padding:1rem;border-radius:8px">'
        f'<h3 style="margin:0">Estimated failure probability: {probability:.1%}</h3>'
        f'<p style="margin:0;color:{color}">{tier}</p></div>',
        unsafe_allow_html=True,
    )
    anomalies = sensor_anomalies(readings, metrics["feature_importances"])
    st.subheader("Top contributing sensor anomalies")
    if anomalies.empty:
        st.success("No sensor readings are outside the configured operating ranges.")
    else:
        st.dataframe(anomalies.drop(columns="Feature importance"), hide_index=True)


def render_model_insights(metrics: dict[str, Any]) -> None:
    comparison = pd.DataFrame(metrics["comparison"]).T.reset_index(names="Model")
    st.subheader("Model comparison")
    st.dataframe(
        comparison.style.format(
            {column: "{:.3f}" for column in comparison.columns if column != "Model"}
        ),
        use_container_width=True,
        hide_index=True,
    )
    roc_data = metrics["roc_curve"]
    roc = go.Figure()
    roc.add_trace(
        go.Scatter(
            x=roc_data["false_positive_rate"],
            y=roc_data["true_positive_rate"],
            mode="lines",
            name=f"ROC (AUC {metrics['selected_metrics']['roc_auc']:.3f})",
            line={"color": "#42d6a4"},
        )
    )
    roc.add_trace(
        go.Scatter(
            x=[0, 1], y=[0, 1], mode="lines", name="Chance", line={"dash": "dash"}
        )
    )
    roc.update_layout(title="Best model ROC curve", xaxis_title="False positive rate", yaxis_title="True positive rate")
    matrix = np.asarray(metrics["confusion_matrix"])
    left, right = st.columns(2)
    with left:
        st.plotly_chart(roc, use_container_width=True)
    with right:
        st.plotly_chart(
            px.imshow(
                matrix,
                text_auto=True,
                labels={"x": "Predicted", "y": "Actual", "color": "Machines"},
                x=["Healthy", "Failure"],
                y=["Healthy", "Failure"],
                title="Best model confusion matrix",
                color_continuous_scale="Teal",
            ),
            use_container_width=True,
        )
    importance = pd.DataFrame(
        metrics["feature_importances"].items(), columns=["Feature", "Importance"]
    ).head(10)
    st.plotly_chart(
        px.bar(
            importance.sort_values("Importance"),
            x="Importance",
            y="Feature",
            orientation="h",
            title="Top predictive features",
            color_discrete_sequence=["#42d6a4"],
        ),
        use_container_width=True,
    )


def main() -> None:
    st.set_page_config(page_title="Predictive Maintenance", page_icon="⚙️", layout="wide")
    apply_theme()
    st.title("⚙️ Predictive Maintenance Control Center")
    st.caption("Industrial fleet health, failure-risk scoring, and actionable maintenance insights")
    missing = [path for path in (DATA_PATH, MODEL_PATH, METRICS_PATH) if not path.exists()]
    if missing:
        st.error(
            "Required data or model files are missing. Run `python data_generator.py` "
            "followed by `python train_model.py` from the project directory."
        )
        st.stop()

    try:
        model = load_model()
        metrics = load_metrics()
        raw_data = pd.read_csv(DATA_PATH)
        featured = engineer_features(raw_data)
        featured["failure_probability"] = model["pipeline"].predict_proba(
            featured[model["feature_columns"]]
        )[:, 1]
    except (OSError, ValueError, KeyError) as error:
        st.error(f"Could not load the maintenance data or model: {error}")
        st.stop()

    fleet_tab, simulator_tab, insights_tab = st.tabs(
        ["Fleet Health Overview", "Live Equipment Simulator", "Model Performance & Insights"]
    )
    with fleet_tab:
        render_fleet_overview(featured, metrics)
    with simulator_tab:
        render_simulator(model, metrics, raw_data)
    with insights_tab:
        render_model_insights(metrics)


if __name__ == "__main__":
    main()
