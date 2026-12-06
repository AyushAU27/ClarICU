"""
ClarICU: Clinical Feature Engineering Pipeline
Extracts 92 physiological, laboratory, temporal, missingness, and trajectory features.
"""
import numpy as np
import pandas as pd

RAW_VITAL_MAP = {
    "HR": "heart_rate",
    "O2Sat": "spo2",
    "Temp": "temp",
    "SBP": "sbp",
    "MAP": "map_bp",
    "DBP": "dbp",
    "Resp": "resp_rate",
    "WBC": "wbc",
    "Lactate": "lactate",
    "Creatinine": "creatinine"
}

RAW_COLS = list(RAW_VITAL_MAP.values())

PLAUSIBILITY_RANGES = {
    "heart_rate": (1.0, 300.0),
    "spo2": (1.0, 100.0),
    "temp": (25.0, 45.0),
    "sbp": (1.0, 300.0),
    "map_bp": (1.0, 250.0),
    "dbp": (1.0, 200.0),
    "resp_rate": (1.0, 100.0),
    "wbc": (0.01, 300.0),
    "lactate": (0.01, 50.0),
    "creatinine": (0.01, 50.0),
}

def get_feature_column_names():
    base = RAW_COLS.copy()
    rate = [f"{col}_rate_1h" for col in RAW_COLS]
    trend = [f"{col}_trend_4h" for col in RAW_COLS]
    roll_mean = [f"{col}_rolling_mean_4h" for col in RAW_COLS]
    roll_std = [f"{col}_rolling_std_4h" for col in RAW_COLS]
    roll_min = [f"{col}_rolling_min_4h" for col in RAW_COLS]
    roll_max = [f"{col}_rolling_max_4h" for col in RAW_COLS]
    missing = [f"{col}_missing" for col in RAW_COLS]
    invalid = [f"{col}_invalid" for col in RAW_COLS]
    time_cols = ["icu_hour", "icu_hour_log1p"]
    
    feature_cols = (
        base + rate + trend + roll_mean + roll_std + roll_min + roll_max + missing + invalid + time_cols
    )
    return list(dict.fromkeys(feature_cols))

def engineer_features(df_raw):
    """
    Ingests hourly patient records and returns DataFrame with 92 engineered features.
    """
    df = df_raw.copy()
    
    # 1. Ensure required columns exist
    for col in RAW_COLS:
        if col not in df.columns:
            df[col] = np.nan
            
    # 2. Compute original missingness flags before imputation
    for col in RAW_COLS:
        df[f"{col}_missing"] = df[col].isna().astype("int8")
        
    # 3. Quality screen & invalid flags
    for col in RAW_COLS:
        lower, upper = PLAUSIBILITY_RANGES[col]
        vals = pd.to_numeric(df[col], errors="coerce").to_numpy()
        invalid_mask = (~np.isfinite(vals)) | (vals < lower) | (vals > upper)
        invalid_mask &= df[col].notna().to_numpy()
        df[f"{col}_invalid"] = invalid_mask.astype("int8")
        df.loc[invalid_mask, col] = np.nan
        
    # Re-verify missing flag after screening
    for col in RAW_COLS:
        df[f"{col}_missing"] = df[col].isna().astype("int8")
        
    # 4. Forward-fill within patient stay
    df[RAW_COLS] = df.groupby("patient_id", sort=False)[RAW_COLS].ffill()
    
    # 5. Temporal trend and rolling statistics
    for col in RAW_COLS:
        grouped = df.groupby("patient_id", sort=False)[col]
        
        # Rate 1h (delta from previous hour)
        df[f"{col}_rate_1h"] = grouped.diff().astype("float32")
        
        # 4h rolling statistics
        roll_mean = grouped.transform(lambda s: s.rolling(window=4, min_periods=1).mean()).astype("float32")
        df[f"{col}_rolling_mean_4h"] = roll_mean
        
        # Trend 4h (delta of rolling mean)
        df[f"{col}_trend_4h"] = roll_mean.groupby(df["patient_id"], sort=False).diff().astype("float32")
        
        # Rolling std
        df[f"{col}_rolling_std_4h"] = grouped.transform(lambda s: s.rolling(window=4, min_periods=2).std()).astype("float32")
        
        # Rolling min & max
        df[f"{col}_rolling_min_4h"] = grouped.transform(lambda s: s.rolling(window=4, min_periods=1).min()).astype("float32")
        df[f"{col}_rolling_max_4h"] = grouped.transform(lambda s: s.rolling(window=4, min_periods=1).max()).astype("float32")
        
    # 6. Time features
    df["icu_hour"] = df["hour"].astype("float32")
    df["icu_hour_log1p"] = np.log1p(df["hour"].clip(lower=0).astype("float32")).astype("float32")
    
    return df
