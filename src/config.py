from pathlib import Path

ROOT_DIR=Path(__file__).resolve().parent.parent

#Data Directories

RAW_DATA_DIR=ROOT_DIR/"data"/"raw"
PROCESSED_DATA_DIR=ROOT_DIR/"data"/"processed"
MODELS_DIR=ROOT_DIR/"models"

#Exract file path
RAW_TRAIN_CSV=RAW_DATA_DIR/"fraudtrain.csv"
RAW_TEST_CSV=RAW_DATA_DIR/"fraudtest.csv"

PROCESSED_TRAIN_PARQUET=PROCESSED_DATA_DIR/"train_clean.parquet"
PROCESSED_TEST_PARQUET=PROCESSED_DATA_DIR/"test_clean.parquet"

#Project wide constraints
TARGET_COL="is_fraud"
RANDOM_STATE=42

#Columns that are pure identifiers or leak personal info without predictive signal
DROP_COLS=[
    "Unnamed: 0",
    "first",
    "last",
    "streeet",
    "trans_num",
]
