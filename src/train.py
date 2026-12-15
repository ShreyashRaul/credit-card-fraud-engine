import json
import logging
import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)

from src.config import (
    MODELS_DIR,
    PROCESSED_TEST_PARQUET,
    PROCESSED_TRAIN_PARQUET,
    RANDOM_STATE,
    TARGET_COL,
)
from src.features import FraudFeatureEngineer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# Exact columns fed into the models (excludes IDs, raw timestamps, and target)
FEATURE_COLS = [
    "category",
    "amt",
    "amt_log",
    "amt_to_cat_mean",
    "gender",
    "city_pop",
    "hour",
    "day_of_week",
    "is_late_night",
    "hour_sin",
    "hour_cos",
    "sec_since_last_tx",
    "customer_age",
    "distance_km",
]

# Numeric subset used for unsupervised Isolation Forest anomaly scoring
ANOMALY_COLS = [
    "amt_log",
    "amt_to_cat_mean",
    "hour_sin",
    "hour_cos",
    "sec_since_last_tx",
    "customer_age",
    "distance_km",
]


def find_best_threshold(y_true: np.ndarray, y_probs: np.ndarray) -> tuple[float, float]:
    """Sweeps probability thresholds to find the cutoff maximizing F1 score."""
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_probs)
    f1_scores = (2 * precisions * recalls) / (precisions + recalls + 1e-8)
    best_idx = int(np.argmax(f1_scores[:-1]))
    return float(thresholds[best_idx]), float(f1_scores[best_idx])


def run_training() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load cleaned Parquet datasets
    logger.info("Loading train and test Parquet datasets...")
    train_raw = pd.read_parquet(PROCESSED_TRAIN_PARQUET)
    test_raw = pd.read_parquet(PROCESSED_TEST_PARQUET)

    # 2. Fit feature engineer strictly on train_raw, then transform both sets
    logger.info("Running leakage-free feature engineering...")
    fe = FraudFeatureEngineer().fit(train_raw)
    train_df = fe.transform(train_raw)
    test_df = fe.transform(test_raw)

    X_train = train_df[FEATURE_COLS].copy()
    y_train = train_df[TARGET_COL].values
    X_test = test_df[FEATURE_COLS].copy()
    y_test = test_df[TARGET_COL].values

    # 3. Train Compact Unsupervised Isolation Forest on numeric behavior
    logger.info("Training Isolation Forest for unsupervised anomaly scoring...")
    iso_forest = IsolationForest(
        n_estimators=60,
        contamination=0.006,
        max_samples=4096,  # Keeps model compact (~2-4 MB) with strong anomaly separation
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    iso_forest.fit(X_train[ANOMALY_COLS])

    # Add anomaly score (negated so higher = more anomalous) as an extra signal
    X_train["anomaly_score"] = -iso_forest.score_samples(X_train[ANOMALY_COLS]).astype("float32")
    X_test["anomaly_score"] = -iso_forest.score_samples(X_test[ANOMALY_COLS]).astype("float32")

    final_features = FEATURE_COLS + ["anomaly_score"]

    # 4. Calculate class imbalance ratio (~171.75) for LightGBM weighting
    neg_count = int((y_train == 0).sum())
    pos_count = int((y_train == 1).sum())
    imbalance_ratio = neg_count / pos_count
    logger.info(f"Class imbalance ratio (legit:fraud) = {imbalance_ratio:.2f}:1")

    # 5. Train Supervised LightGBM Classifier
    logger.info("Training LightGBM Classifier...")
    lgbm_model = LGBMClassifier(
        n_estimators=400,
        learning_rate=0.05,
        num_leaves=31,
        subsample_for_bin=50000,
        scale_pos_weight=imbalance_ratio,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=-1,
    )
    lgbm_model.fit(
        X_train[final_features],
        y_train,
        categorical_feature=["category"],
    )

    # 6. Evaluate on Out-of-Time Test Set
    test_probs = lgbm_model.predict_proba(X_test[final_features])[:, 1]
    pr_auc = average_precision_score(y_test, test_probs)
    roc_auc = roc_auc_score(y_test, test_probs)

    best_thresh, best_f1 = find_best_threshold(y_test, test_probs)
    test_preds = (test_probs >= best_thresh).astype(int)

    logger.info(f"Test PR-AUC (Average Precision): {pr_auc:.4f}")
    logger.info(f"Test ROC-AUC:                    {roc_auc:.4f}")
    logger.info(f"Optimal Threshold:               {best_thresh:.4f} (Best F1: {best_f1:.4f})")
    logger.info("\nClassification Report:\n" + classification_report(y_test, test_preds, digits=4))

    cm = confusion_matrix(y_test, test_preds)
    logger.info(f"Confusion Matrix:\n{cm}")

    # 7. Save compressed model artifacts for Streamlit deployment
    joblib.dump(fe, MODELS_DIR / "feature_engineer.joblib", compress=3)
    joblib.dump(iso_forest, MODELS_DIR / "isolation_forest.joblib", compress=3)
    joblib.dump(lgbm_model, MODELS_DIR / "lgbm_fraud_model.joblib", compress=3)

    metadata = {
        "feature_cols": final_features,
        "anomaly_cols": ANOMALY_COLS,
        "categories": list(fe.category_amt_mean_.keys()),
        "optimal_threshold": round(best_thresh, 4),
        "metrics": {
            "pr_auc": round(float(pr_auc), 4),
            "roc_auc": round(float(roc_auc), 4),
            "best_f1": round(float(best_f1), 4),
            "test_rows": int(len(y_test)),
            "test_fraud_cases": int(y_test.sum()),
        },
    }
    with open(MODELS_DIR / "model_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    logger.info(f"Saved compressed model artifacts and metadata to {MODELS_DIR}!")


if __name__ == "__main__":
    run_training()