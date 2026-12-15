import json
import sys
from pathlib import Path

# Ensure Streamlit finds src/ when launched from any directory
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import shap
import streamlit as st

from src.config import MODELS_DIR

st.set_page_config(
    page_title="Real-Time Credit Card Fraud Engine",
    page_icon="🛡️",
    layout="wide",
)


@st.cache_resource
def load_artifacts():
    """Loads saved feature engineer, Isolation Forest, LightGBM model, SHAP explainer, and metadata."""
    fe = joblib.load(MODELS_DIR / "feature_engineer.joblib")
    iso_forest = joblib.load(MODELS_DIR / "isolation_forest.joblib")
    lgbm_model = joblib.load(MODELS_DIR / "lgbm_fraud_model.joblib")
    with open(MODELS_DIR / "model_metadata.json", "r") as f:
        metadata = json.load(f)
    explainer = shap.TreeExplainer(lgbm_model)
    return fe, iso_forest, lgbm_model, explainer, metadata


fe, iso_forest, lgbm_model, explainer, metadata = load_artifacts()
optimal_thresh = metadata["optimal_threshold"]
metrics = metadata["metrics"]

# --- Header & Top KPI Banner ---
st.title("🛡️ Real-Time Credit Card Fraud & Anomaly Detection Engine")
st.markdown(
    "Hybrid **Isolation Forest + LightGBM** risk scoring pipeline trained on **1.29M Sparkov transactions** "
    "and validated on **555K out-of-time transactions**."
)

kpi1, kpi2, kpi3, kpi4 = st.columns(4)
kpi1.metric("Test PR-AUC", f"{metrics['pr_auc']:.4f}")
kpi2.metric("Test ROC-AUC", f"{metrics['roc_auc']:.4f}")
kpi3.metric("Optimal F1-Score", f"{metrics['best_f1']:.4f}")
kpi4.metric("Decision Threshold", f"{optimal_thresh:.4f}")

st.divider()

# --- Interactive Transaction Simulator ---
st.subheader("💳 Live Transaction Risk Simulator")
col_input, col_result = st.columns([1.1, 1.2], gap="large")

with col_input:
    st.markdown("**1. Enter Transaction Details**")
    category = st.selectbox(
        "Merchant Category",
        options=sorted(metadata["categories"]),
        index=sorted(metadata["categories"]).index("shopping_net")
        if "shopping_net" in metadata["categories"]
        else 0,
    )
    amt = st.number_input("Transaction Amount ($)", min_value=1.0, max_value=25000.0, value=650.0, step=10.0)
    hour = st.slider("Hour of Day (0 = Midnight, 23 = 11 PM)", min_value=0, max_value=23, value=2)
    sec_since_last_tx = st.number_input(
        "Seconds Since Previous Card Swipe",
        min_value=1,
        max_value=172800,
        value=45,
        help="Rapid consecutive swipes (e.g., < 120 seconds) indicate card testing.",
    )

    c1, c2 = st.columns(2)
    with c1:
        customer_age = st.slider("Cardholder Age", min_value=18, max_value=95, value=52)
        distance_km = st.slider("Home-to-Merchant Distance (km)", min_value=0.0, max_value=150.0, value=82.0)
    with c2:
        gender_label = st.selectbox("Cardholder Gender", options=["Female", "Male"])
        city_pop = st.number_input("City Population", min_value=100, max_value=3000000, value=50000, step=5000)

# Build single-row feature vector matching training schema
cat_avg = fe.category_amt_mean_.get(category, fe.global_amt_mean_)
row_dict = {
    "category": category,
    "amt": float(amt),
    "amt_log": float(np.log1p(amt)),
    "amt_to_cat_mean": float(amt / (cat_avg + 1e-5)),
    "gender": 1 if gender_label == "Male" else 0,
    "city_pop": int(city_pop),
    "hour": int(hour),
    "day_of_week": 5,
    "is_late_night": 1 if hour in [22, 23, 0, 1, 2, 3] else 0,
    "hour_sin": float(np.sin(2 * np.pi * hour / 24.0)),
    "hour_cos": float(np.cos(2 * np.pi * hour / 24.0)),
    "sec_since_last_tx": float(sec_since_last_tx),
    "customer_age": float(customer_age),
    "distance_km": float(distance_km),
}

input_df = pd.DataFrame([row_dict])
input_df["category"] = pd.Categorical(input_df["category"], categories=sorted(metadata["categories"]))

# Score with Isolation Forest + LightGBM
anomaly_score = float(-iso_forest.score_samples(input_df[metadata["anomaly_cols"]])[0])
input_df["anomaly_score"] = anomaly_score

feature_cols = metadata["feature_cols"]
fraud_prob = float(lgbm_model.predict_proba(input_df[feature_cols])[0, 1])

with col_result:
    st.markdown("**2. Real-Time Risk Decision & Explainability**")

    if fraud_prob >= optimal_thresh:
        st.error(f"🚨 **BLOCK TRANSACTION** — Fraud Probability: **{fraud_prob * 100:.2f}%** (Threshold: {optimal_thresh * 100:.1f}%)")
    elif fraud_prob >= optimal_thresh * 0.65:
        st.warning(f"⚠️ **STEP-UP OTP VERIFICATION** — Elevated Risk: **{fraud_prob * 100:.2f}%**")
    else:
        st.success(f"✅ **APPROVE TRANSACTION** — Low Fraud Risk: **{fraud_prob * 100:.2f}%**")

    m1, m2, m3 = st.columns(3)
    m1.metric("Fraud Score", f"{fraud_prob:.4f}")
    m2.metric("Isolation Anomaly Score", f"{anomaly_score:.4f}")
    m3.metric("Spend vs. Category Avg", f"{row_dict['amt_to_cat_mean']:.2f}x")

    # SHAP Explanation Chart for this single transaction
    shap_vals = explainer.shap_values(input_df[feature_cols])
    if isinstance(shap_vals, list):
        sv = shap_vals[1][0]
    else:
        sv = shap_vals[0]

    shap_df = pd.DataFrame({"Feature": feature_cols, "SHAP Impact": sv}).sort_values(
        by="SHAP Impact", key=abs, ascending=True
    ).tail(8)

    colors = ["#d9534f" if val > 0 else "#2b5c8f" for val in shap_df["SHAP Impact"]]
    fig = go.Figure(
        go.Bar(
            x=shap_df["SHAP Impact"],
            y=shap_df["Feature"],
            orientation="h",
            marker_color=colors,
        )
    )
    fig.update_layout(
        title="Top 8 Risk Drivers (SHAP Log-Odds Impact)",
        xaxis_title="Impact on Fraud Risk (Red = Increases Risk, Blue = Decreases Risk)",
        height=340,
        margin=dict(l=10, r=10, t=40, b=10),
    )
    st.plotly_chart(fig, use_container_width=True)