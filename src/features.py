import pandas as pd
import numpy as np

def haversine_km(lat1:pd.Series,lon1:pd.Series,lat2:pd.Series,lon2:pd.Series)->pd.Series:
    """Computes great-circle distance in kilometers between two GPS coordinationp pairs"""
    r=6371.0
    phi1,phi2=np.radians(lat1),np.radians(lat2)
    dphi=np.radians(lat2-lat1)
    dlambda=np.radians(lon2-lon1)

    a=np.sin(dphi/2.0)**2+np.cos(phi1)*np.cos(phi2)*np.sin(dlambda/2.0)**2
    return (2*r*np.arcsin(np.sqrt(a))).astype("float32")

class FraudFeatureEngineer:
    """
    Leakage-free feature engineering pipeline for Sparkov credit card transactions.
    Learns category spending baselines strictly from training data during .fit(),
    then applies deterministic domain features during .transform().
    """

    def __init__(self)->None:
        self.category_amt_mean_:dict[str,float]={}
        self.global_amt_mean_:float=0.0

    def fit(self,df:pd.DataFrame)->"FraudFeatureEngineer":
        """Learns avg transaction amount oer merchant catogory from training set only"""
        self.global_amt_mean_=float(df["amt"].mean())
        self.category_amt_mean_=df.groupby("category")["amt"].mean().to_dict()
        return self

    def transform(self,df:pd.DataFrame)->pd.DataFrame:
        """Creates temporal, behavioral velocity, spending ratio, and demographic features."""
        data=df.copy()

        # Ensure timestamps are proper datetime objects
        data["trans_date_trans_time"] = pd.to_datetime(data["trans_date_trans_time"])
        data["dob"] = pd.to_datetime(data["dob"])

        # Sort by cardholder and time so velocity calculations follow chronological order
        data = data.sort_values(["cc_num", "trans_date_trans_time"]).reset_index(drop=True)

        # 1. Temporal features (capturing late-night fraud spikes)
        data["hour"] = data["trans_date_trans_time"].dt.hour.astype("int8")
        data["day_of_week"] = data["trans_date_trans_time"].dt.dayofweek.astype("int8")
        data["is_late_night"] = data["hour"].isin([22, 23, 0, 1, 2, 3]).astype("int8")

        # Cyclical encoding so hour 23 and hour 0 are treated as close together
        data["hour_sin"] = np.sin(2 * np.pi * data["hour"] / 24.0).astype("float32")
        data["hour_cos"] = np.cos(2 * np.pi * data["hour"] / 24.0).astype("float32")

        # 2. Spending & category ratio features (using training-set category baselines)
        cat_avg = data["category"].map(self.category_amt_mean_).fillna(self.global_amt_mean_)
        data["amt_log"] = np.log1p(data["amt"]).astype("float32")
        data["amt_to_cat_mean"] = (data["amt"] / (cat_avg + 1e-5)).astype("float32")

        # 3. Card velocity: seconds since the previous transaction on the same credit card
        time_diff = data.groupby("cc_num")["trans_date_trans_time"].diff().dt.total_seconds()
        data["sec_since_last_tx"] = time_diff.fillna(86400.0).clip(lower=0).astype("float32")

        # 4. Demographics & Spatial interaction
        data["customer_age"] = (
            (data["trans_date_trans_time"] - data["dob"]).dt.days / 365.25
        ).astype("float32")
        data["distance_km"] = haversine_km(
            data["lat"], data["long"], data["merch_lat"], data["merch_long"]
        )

        # 5. Encode categorical columns cleanly for LightGBM / XGBoost
        data["gender"] = (data["gender"] == "M").astype("int8")
        data["category"] = data["category"].astype("category")

        return data
