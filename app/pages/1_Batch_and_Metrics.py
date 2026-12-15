import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.figure_factory as ff
import streamlit as st

from src.config import MODELS_DIR

st.set_page_config(
    page_title="Model Metrics & Batch Scoring",
    page_icon="📊",
    layout="wide",
)


@st.cache_resource
def load_artifacts():
    fe = joblib.load(MODELS_DIR / "feature_engineer.joblib")
    iso_forest = joblib.load(MODELS_DIR / "isolation_forest.joblib")
    lgbm_model = joblib.load(MODELS_DIR / "lgbm_fraud_model.joblib")
    with open(MODELS_DIR / "model_metadata.json", "r") as f:
        metadata = json.load(f)
    return fe, iso_forest, lgbm_model, metadata


fe, iso_forest, lgbm_model, metadata = load_artifacts()
optimal_thresh = metadata["optimal_threshold"]
metrics = metadata["metrics"]

st.title("📊 Model Evaluation & Batch Transaction Scoring")
st.markdown(
    "Out-of-time validation performance across **555,719 test transactions** and batch risk screening."
)

# --- Section 1: Validation Metrics & Confusion Matrix ---
col_cm, col_imp = st.columns([1, 1.2], gap="large")

with col_cm:
    st.subheader("Confusion Matrix (Out-of-Time Test Set)")
    # Confusion matrix values from test evaluation: [[TN, FP], [FN, TP]]
    z = [[553432, 142], [434, 1711]]
    x_labels = ["Predicted Legit (0)", "Predicted Fraud (1)"]
    y_labels = ["Actual Legit (0)", "Actual Fraud (1)"]

    fig_cm = ff.create_annotated_heatmap(
        z=z,
        x=x_labels,
        y=y_labels,
        annotation_text=[[f"{val:,}" for val in row] for row in z],
        colorscale="Blues",
    )
    fig_cm.update_layout(height=360, margin=dict(l=10, r=10, t=30, b=10))
    st.plotly_chart(fig_cm, use_container_width=True)

    st.info(
        f"**Precision:** 92.34% | **Recall:** 79.77% | **False Positive Rate:** 0.026% "
        f"(only 142 false alerts out of 553,574 legitimate transactions)."
    )

with col_imp:
    st.subheader("Global Feature Importance (LightGBM Split Gain)")
    imp_df = pd.DataFrame(
        {
            "Feature": metadata["feature_cols"],
            "Importance": lgbm_model.booster_.feature_importance(importance_type="gain"),
        }
    ).sort_values("Importance", ascending=True)

    fig_imp = px.bar(
        imp_df,
        x="Importance",
        y="Feature",
        orientation="h",
        color="Importance",
        color_continuous_scale="Reds",
    )
    fig_imp.update_layout(height=420, margin=dict(l=10, r=10, t=20, b=10), coloraxis_showscale=False)
    st.plotly_chart(fig_imp, use_container_width=True)

st.divider()

# --- Section 2: Batch CSV Risk Scorer ---
st.subheader("📂 Batch CSV Transaction Scorer")
st.markdown(
    "Upload a CSV containing Sparkov transaction columns (`cc_num`, `trans_date_trans_time`, "
    "`category`, `amt`, `gender`, `city_pop`, `dob`, `lat`, `long`, `merch_lat`, `merch_long`), "
    "or run the built-in demo batch below."
)

uploaded_file = st.file_uploader("Upload Transactions CSV", type=["csv"])

if uploaded_file is None:
    st.caption("No CSV uploaded — showing a built-in 5-transaction demo batch:")
    sample_df = pd.DataFrame(
        [
            {
                "cc_num": 1001,
                "trans_date_trans_time": "2020-06-21 02:14:00",
                "category": "shopping_net",
                "amt": 890.50,
                "gender": "M",
                "city_pop": 45000,
                "dob": "1972-04-10",
                "lat": 40.71,
                "long": -74.00,
                "merch_lat": 41.20,
                "merch_long": -73.50,
            },
            {
                "cc_num": 1001,
                "trans_date_trans_time": "2020-06-21 02:15:10",
                "category": "misc_net",
                "amt": 740.00,
                "gender": "M",
                "city_pop": 45000,
                "dob": "1972-04-10",
                "lat": 40.71,
                "long": -74.00,
                "merch_lat": 41.10,
                "merch_long": -73.80,
            },
            {
                "cc_num": 1002,
                "trans_date_trans_time": "2020-06-21 13:30:00",
                "category": "grocery_pos",
                "amt": 54.20,
                "gender": "F",
                "city_pop": 120000,
                "dob": "1988-09-22",
                "lat": 34.05,
                "long": -118.24,
                "merch_lat": 34.08,
                "merch_long": -118.20,
            },
            {
                "cc_num": 1003,
                "trans_date_trans_time": "2020-06-21 18:10:00",
                "category": "gas_transport",
                "amt": 38.75,
                "gender": "F",
                "city_pop": 28000,
                "dob": "1995-01-15",
                "lat": 41.87,
                "long": -87.62,
                "merch_lat": 41.90,
                "merch_long": -87.65,
            },
            {
                "cc_num": 1004,
                "trans_date_trans_time": "2020-06-21 23:48:00",
                "category": "grocery_pos",
                "amt": 345.00,
                "gender": "M",
                "city_pop": 62000,
                "dob": "1965-11-03",
                "lat": 29.76,
                "long": -95.36,
                "merch_lat": 30.15,
                "merch_long": -95.10,
            },
        ]
    )
    raw_batch = sample_df
else:
    raw_batch = pd.read_csv(uploaded_file)

try:
    featured_batch = fe.transform(raw_batch)
    featured_batch["category"] = pd.Categorical(
        featured_batch["category"], categories=sorted(metadata["categories"])
    )
    featured_batch["anomaly_score"] = -iso_forest.score_samples(
        featured_batch[metadata["anomaly_cols"]]
    ).astype("float32")

    probs = lgbm_model.predict_proba(featured_batch[metadata["feature_cols"]])[:, 1]
    featured_batch["fraud_probability"] = np.round(probs, 4)
    featured_batch["risk_decision"] = np.where(
        probs >= optimal_thresh,
        "BLOCK",
        np.where(probs >= optimal_thresh * 0.65, "STEP-UP OTP", "APPROVE"),
    )

    display_cols = [
        "cc_num",
        "trans_date_trans_time",
        "category",
        "amt",
        "sec_since_last_tx",
        "anomaly_score",
        "fraud_probability",
        "risk_decision",
    ]
    st.dataframe(featured_batch[display_cols], use_container_width=True)

    csv_out = featured_batch[display_cols].to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇️ Download Scored Fraud Report (CSV)",
        data=csv_out,
        file_name="scored_fraud_report.csv",
        mime="text/csv",
    )
except Exception as e:
    st.error(f"Could not score uploaded file. Ensure all required columns are present. Details: {e}")