import logging 
import pandas as pd 

from src.config import (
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
logger=logging.getLogger(__name__)

def load_and_clean_csv(filepath,dataset_name: str)->pd.DataFrame:
    """reads raw sparkov csv , validates taget,optimizes memory and drops ID noise"""
    if not filepath.exists():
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

    #pasre transaction timestamp nad date of birth into prper datetime
    df["trans_date_trans_time"]=pd.to_datetime(df["trans_date_trans_time"])

    #optimzie numeric memory usage (float64 -> float32 cuts ram usage nearly to half)
    float_cols=df.select_dtypes(include=["float64"]).columns
    df[float_cols]=df[float_cols].astype("float32")
    df[TARGET_COL]=df[TARGET_COL].astype("int8")

    fraud_rate=df[TARGET_COL].mean()*100
    logger.info(
        f"{dataset_name} cleaned shape: {df.shape} | Fraud rate : {fraud_rate:.3f}%"

    )
    return df

def run_ingestion()->None:
    """Main ingestion pipeline: csv->cleaned parquet"""
    PROCESSED_DATA_DIR.mkdir(parents=True,exist_ok=True)

    train_df=load_and_clean_csv(RAW_TRAIN_CSV,"Train Set")
    test_df=load_and_clean_csv(RAW_TEST_CSV,"Test Set")

    logger.info("Saving compressed Parquet files to data/proccesed/...")
    train_df.to_parquet(PROCESSED_TRAIN_PARQUET,index=False)
    test_df.to_parquet(PROCESSED_TEST_PARQUET,index=False)
    logger.info("Data ingestion completed succesfully!")

if __name__=="__main__":
    run_ingestion()

