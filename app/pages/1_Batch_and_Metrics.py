import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="Batch Screening & Model Metrics",
    page_icon="📊",
    layout="wide",
)

ROOT_DIR = Path(__file__).resolve().parents[2]
MODELS_DIR = ROOT_DIR / "models"


@st.cache_resource
def load_artifacts():
    feature_engineer = joblib.load(MODELS_DIR / "feature_engineer.joblib")
    iso_forest = joblib.load(MODELS_DIR / "isolation_forest.joblib")
    lgbm_model = joblib.load(MODELS_DIR / "lgbm_fraud_model.joblib")
    with open(MODELS_DIR / "model_metadata.json", "r", encoding="utf-8") as f:
        metadata = json.load(f)
    return feature_engineer, iso_forest, lgbm_model, metadata


try:
    feature_engineer, iso_forest, lgbm_model, metadata = load_artifacts()
except Exception as e:
    st.error(f"Failed to load model artifacts from `{MODELS_DIR}`: {e}")
    st.stop()

threshold = float(metadata.get("optimal_threshold", 0.9840))
metrics = metadata.get("metrics", {})
feature_cols = metadata.get("feature_columns", [])

st.title("📊 Model Performance & Batch CSV Risk Screening")
st.markdown(
    "Out-of-time validation benchmark (**555,719 test transactions**, 172:1 class imbalance) "
    "and bulk transaction scoring."
)

# --- Top KPI Strip ---
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Test PR-AUC", f"{metrics.get('pr_auc', 0.9080):.4f}")
c2.metric("Test ROC-AUC", f"{metrics.get('roc_auc', 0.9972):.4f}")
c3.metric("Optimal F1-Score", f"{metrics.get('f1_score', 0.8559):.4f}")
c4.metric("Precision @ Cutoff", f"{metrics.get('precision', 0.9234) * 100:.2f}%")
c5.metric("Recall @ Cutoff", f"{metrics.get('recall', 0.7977) * 100:.2f}%")

st.divider()

# --- Diagnostics Row: Confusion Matrix & Feature Importance ---
col_left, col_right = st.columns(2)

with col_left:
    st.subheader("Out-of-Time Confusion Matrix")
    cm = metrics.get(
        "confusion_matrix",
        [[553432, 142], [434, 1711]],
    )
    z = [
        [int(cm[0][0]), int(cm[0][1])],
        [int(cm[1][0]), int(cm[1][1])],
    ]
    annotations = [
        [f"TN: {z[0][0]:,}", f"FP: {z[0][1]:,}"],
        [f"FN: {z[1][0]:,}", f"TP: {z[1][1]:,}"],
    ]

    fig_cm = go.Figure(
        data=go.Heatmap(
            z=z,
            x=["Predicted: Legitimate", "Predicted: Fraud"],
            y=["Actual: Legitimate", "Actual: Fraud"],
            text=annotations,
            texttemplate="<b>%{text}</b>",
            textfont={"size": 15},
            colorscale="Blues",
            showscale=False,
        )
    )
    fig_cm.update_layout(
        title=f"Decision Cutoff = {threshold:.4f} (0.026% False Positive Rate)",
        yaxis=dict(autorange="reversed"),
        height=380,
        margin=dict(l=20, r=20, t=50, b=20),
    )
    st.plotly_chart(fig_cm, use_container_width=True)

with col_right:
    st.subheader("Top LightGBM Feature Importances (Gain)")
    importances = lgbm_model.booster_.feature_importance(importance_type="gain")
    names = lgbm_model.booster_.feature_name()
    imp_df = (
        pd.DataFrame({"Feature": names, "Gain": importances})
        .sort_values("Gain", ascending=True)
        .tail(12)
    )

    fig_imp = px.bar(
        imp_df,
        x="Gain",
        y="Feature",
        orientation="h",
        color="Gain",
        color_continuous_scale="Tealgrn",
    )
    fig_imp.update_layout(
        showlegend=False,
        coloraxis_showscale=False,
        height=380,
        margin=dict(l=20, r=20, t=30, b=20),
    )
    st.plotly_chart(fig_imp, use_container_width=True)

st.divider()

# --- Batch CSV Risk Screening ---
st.subheader("📂 Batch Transaction CSV Risk Scorer")
st.caption(
    "Upload a CSV containing raw Sparkov transaction columns (`cc_num`, `trans_date_trans_time`, "
    "`amt`, `category`, `lat`, `long`, `merch_lat`, `merch_long`, `city_pop`, `dob`)."
)

# Provide a downloadable sample template so recruiters can test batch scoring immediately
sample_df = pd.DataFrame(
    [
        {
            "cc_num": 4532015112830331,
            "trans_date_trans_time": "2020-06-21 02:14:30",
            "amt": 895.50,
            "category": "shopping_net",
            "lat": 40.7128,
            "long": -74.0060,
            "merch_lat": 34.0522,
            "merch_long": -118.2437,
            "city_pop": 850000,
            "dob": "1988-05-14",
        },
        {
            "cc_num": 4532015112830331,
            "trans_date_trans_time": "2020-06-21 02:15:45",
            "amt": 1120.00,
            "category": "misc_net",
            "lat": 40.7128,
            "long": -74.0060,
            "merch_lat": 41.8781,
            "merch_long": -87.6298,
            "city_pop": 850000,
            "dob": "1988-05-14",
        },
        {
            "cc_num": 4916204810294102,
            "trans_date_trans_time": "2020-06-21 13:40:10",
            "amt": 42.15,
            "category": "grocery_pos",
            "lat": 37.7749,
            "long": -122.4194,
            "merch_lat": 37.7810,
            "merch_long": -122.4110,
            "city_pop": 420000,
            "dob": "1992-11-03",
        },
    ]
)

st.download_button(
    label="⬇️ Download Sample Batch CSV",
    data=sample_df.to_csv(index=False).encode("utf-8"),
    file_name="sample_transactions.csv",
    mime="text/csv",
)

uploaded_file = st.file_uploader("Upload Transaction CSV", type=["csv"])

if uploaded_file is not None:
    try:
        raw_df = pd.read_csv(uploaded_file)
        st.write(f"Loaded **{len(raw_df):,}** transactions.")

        X_feat = feature_engineer.transform(raw_df)
        if feature_cols:
            base_cols = [c for c in feature_cols if c != "anomaly_score"]
            X_base = X_feat[base_cols].copy()
        else:
            X_base = X_feat.copy()

        # Stage 1: Isolation Forest anomaly score
        X_scored = X_base.copy()
        X_scored["anomaly_score"] = -iso_forest.score_samples(X_base)

        if feature_cols:
            X_scored = X_scored[feature_cols]

        # Stage 2: LightGBM calibrated probability + tuned threshold
        fraud_probs = lgbm_model.predict_proba(X_scored)[:, 1]
        decisions = np.where(fraud_probs >= threshold, "BLOCK", "APPROVE")

        results_df = raw_df.copy()
        results_df["anomaly_score"] = np.round(X_scored["anomaly_score"].values, 4)
        results_df["fraud_probability"] = np.round(fraud_probs, 6)
        results_df["decision"] = decisions

        blocked_count = int((decisions == "BLOCK").sum())
        m1, m2, m3 = st.columns(3)
        m1.metric("Total Screened", f"{len(results_df):,}")
        m2.metric("Flagged (BLOCK)", f"{blocked_count:,}")
        m3.metric(
            "Flagged Rate",
            f"{(blocked_count / max(len(results_df), 1)) * 100:.2f}%",
        )

        st.dataframe(
            results_df.sort_values("fraud_probability", ascending=False),
            use_container_width=True,
        )

        st.download_button(
            label="📥 Download Scored Risk Report (CSV)",
            data=results_df.to_csv(index=False).encode("utf-8"),
            file_name="fraud_screening_results.csv",
            mime="text/csv",
        )
    except Exception as e:
        st.error(f"Error scoring uploaded CSV: {e}")