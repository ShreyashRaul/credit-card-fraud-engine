# 🛡️ Real-Time Credit Card Fraud & Anomaly Detection Engine

[![Python](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/)
[![LightGBM](https://img.shields.io/badge/Model-LightGBM%20%2B%20Isolation%20Forest-green.svg)](https://lightgbm.readthedocs.io/)
[![GitHub Repo](https://img.shields.io/badge/GitHub-ShreyashRaul%2Fcredit--card--fraud--engine-181717.svg?logo=github)](https://github.com/ShreyashRaul/credit-card-fraud-engine)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit%20Cloud-FF4B4B.svg)](https://credit-card-fraud-engine-dtjynezecqe5jzg3dayqcx.streamlit.app/)

> **Live Interactive App:** [Launch Fraud Risk Simulator on Streamlit Cloud](https://credit-card-fraud-engine-dtjynezecqe5jzg3dayqcx.streamlit.app/)

An end-to-end Machine Learning system that detects fraudulent credit card transactions under extreme class imbalance (**172:1** legitimate-to-fraud ratio). The pipeline combines **unsupervised anomaly scoring (Isolation Forest)** with **supervised gradient boosting (LightGBM)**, post-training **threshold optimization**, **SHAP explainability**, and a multi-page **Streamlit** interface for real-time and batch risk screening.

---

## 📊 Out-of-Time Validation Results

Evaluated strictly on a chronological holdout test split (**555,719 transactions**, 2,145 fraud cases) to prevent temporal data leakage:

| Metric | Score | Business Impact |
| :--- | :---: | :--- |
| **Test PR-AUC (Average Precision)** | **0.9080** | Strong precision-recall separation under 0.39% test fraud prevalence |
| **Test ROC-AUC** | **0.9972** | Near-perfect rank ordering of fraudulent vs. legitimate transactions |
| **Optimal F1-Score** | **0.8559** | Tuned probability decision cutoff at `0.9840` |
| **Precision (at 0.9840 cutoff)** | **92.34%** | Minimizes false customer declines (**0.026% False Positive Rate**) |
| **Recall (at 0.9840 cutoff)** | **79.77%** | Catches **1,711 of 2,145** fraudulent transactions before settlement |

---

## 🏗️ System Architecture

```text
Sparkov Raw CSVs (1.85M rows)
       │
       ▼
[1] Ingestion & Schema Optimization (src/ingest.py)
       │  • Downcasts float64/int64 dtypes & converts to columnar Parquet
       ▼
[2] Leakage-Free Feature Engineering (src/features.py -> FraudFeatureEngineer)
       │  • Fits category spend baselines strictly on train split (.fit / .transform)
       │  • Card velocity (sec_since_last_tx), relative spend (amt_to_cat_mean),
       │    cyclical clock encoding (hour_sin, hour_cos), & Haversine distance
       ▼
[3] Hybrid Two-Stage Modeling (src/train.py)
       │  • Stage 1: Unsupervised Isolation Forest computes behavioral anomaly_score
       │  • Stage 2: Cost-sensitive LightGBM (scale_pos_weight = 171.75) predicts risk
       │  • Stage 3: Precision-Recall curve sweep selects optimal threshold (0.9840)
       ▼
[4] Interactive Risk Engine & Explainability (app/main.py & app/pages/)
          • Live transaction simulator with per-prediction SHAP driver attribution
          • Batch CSV risk screening with downloadable decision reports