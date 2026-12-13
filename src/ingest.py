import logging 
import pandas as pd 

from scr.config import (
    DROP_COLS,
    PROCESSED_DATA_DIR,
    PROCESSED_TEST_PARQUET,
    PROCESSED_TRAIN_PARQUET,
    RAW_TEST_CSV,
    RAW_TRAIN_CSV,
    TARGET_COL,
)

# CONFIGURE CLEAN TERMNAL LOGGING

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger=logging.getlogger(__name__)

def load_and_clean_csv(filepath,dataset_name: str)->pd.dataFrame:
    """reads raw sparkov csv , validates taget,optimizes memory and drops ID noise"""
    if not filepath.exits():
        raise FileNotFoundError(
            f"Missing {dataset_name} at {filepath}. Please place the kagglecsv in data/raw."
        )
    logger.info(f"Loading {dataset_name} from {filepath}...")
    df=pd.read_csv(filepath)
    logger.info(f"{dataset_name} initial shape: {df.shape[0]:,} rows, {df.shape[1]} columns")

    #validate target columns exits 
    if TARGET_COL not in df.columns:
        raise ValueError(f"Expected target column '{TARGET_COL}'not found in {dataset_name}.")

    #drop non productive columns 
    cols_to_drop=[col for col in DROP_COLS if col in df.columns]
    df=df.drop(columns=cols_to_drop)

    

