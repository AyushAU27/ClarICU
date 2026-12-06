"""
ClarICU: Dataset Acquisition and Preprocessing Pipeline
Downloads PhysioNet 2019 Challenge patient files, computes 92 features,
executes patient-level split, fits imputation and scaling strictly on training set,
and serializes prepared cohorts.
"""
import os
import io
import sys
from pathlib import Path
# Ensure claricu root is discoverable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import json
import joblib
import urllib.request
import concurrent.futures
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

from claricu.pipeline.feature_engineering import (
    RAW_VITAL_MAP,
    RAW_COLS,
    get_feature_column_names,
    engineer_features
)

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = str(PROJECT_DIR / "data")
RAW_PSV_DIR = os.path.join(DATA_DIR, "raw_psv")
PROCESSED_DIR = os.path.join(DATA_DIR, "processed")
ARTIFACTS_DIR = str(PROJECT_DIR / "artifacts" / "preprocessing")

os.makedirs(RAW_PSV_DIR, exist_ok=True)
os.makedirs(PROCESSED_DIR, exist_ok=True)
os.makedirs(ARTIFACTS_DIR, exist_ok=True)

def download_patient_file(pid):
    p_str = f"p{pid:06d}"
    local_path = os.path.join(RAW_PSV_DIR, f"{p_str}.psv")
    if os.path.exists(local_path) and os.path.getsize(local_path) > 100:
        return local_path
        
    url = f"https://physionet.org/files/challenge-2019/1.0.0/training/training_setA/{p_str}.psv"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=12) as resp:
            data = resp.read()
            with open(local_path, "wb") as f:
                f.write(data)
        return local_path
    except Exception as e:
        return None

def fetch_physionet_cohort(target_patients=350, max_workers=25):
    print(f"Fetching PhysioNet 2019 cohort ({target_patients} patients)...")
    existing = [f for f in os.listdir(RAW_PSV_DIR) if f.endswith(".psv")]
    if len(existing) >= target_patients:
        print(f"Already have {len(existing)} patient files in {RAW_PSV_DIR}.")
        return [os.path.join(RAW_PSV_DIR, f) for f in existing[:target_patients]]
        
    pids = list(range(1, target_patients + 1))
    downloaded = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        for res in executor.map(download_patient_file, pids):
            if res:
                downloaded.append(res)
    print(f"Successfully obtained {len(downloaded)} patient files.")
    return downloaded

def load_and_preprocess_cohort(file_paths):
    frames = []
    print("Loading and parsing raw patient files...")
    for idx, path in enumerate(file_paths):
        df = pd.read_csv(path, sep="|")
        df = df.rename(columns=RAW_VITAL_MAP)
        df["patient_id"] = idx
        df["hour"] = np.arange(len(df))
        df["label"] = df["SepsisLabel"].astype("int8")
        frames.append(df)
        
    full_df = pd.concat(frames, ignore_index=True)
    print(f"Raw data shape: {full_df.shape} ({full_df['patient_id'].nunique()} patients)")
    print(f"Total Sepsis-positive hours: {full_df['label'].sum()} ({full_df['label'].mean()*100:.2f}%)")
    
    print("Running 92-feature temporal engineering pipeline...")
    engineered_df = engineer_features(full_df)
    feature_cols = get_feature_column_names()
    
    # Patient-level group split
    print("Performing patient-level train/val/test split (70/15/15)...")
    gss_test = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=42)
    train_val_idx, test_idx = next(gss_test.split(engineered_df, groups=engineered_df["patient_id"]))
    
    train_val_df = engineered_df.iloc[train_val_idx].copy()
    test_df = engineered_df.iloc[test_idx].copy()
    
    gss_val = GroupShuffleSplit(n_splits=1, test_size=0.1765, random_state=42) # 0.1765 of 0.85 is ~0.15 of total
    train_idx_rel, val_idx_rel = next(gss_val.split(train_val_df, groups=train_val_df["patient_id"]))
    
    train_df = train_val_df.iloc[train_idx_rel].copy()
    val_df = train_val_df.iloc[val_idx_rel].copy()
    
    # Assert zero patient overlap
    train_pids = set(train_df["patient_id"].unique())
    val_pids = set(val_df["patient_id"].unique())
    test_pids = set(test_df["patient_id"].unique())
    assert len(train_pids.intersection(val_pids)) == 0, "Patient leakage in train-val!"
    assert len(val_pids.intersection(test_pids)) == 0, "Patient leakage in val-test!"
    assert len(train_pids.intersection(test_pids)) == 0, "Patient leakage in train-test!"
    print(f"Split verified: Train={len(train_pids)} pts ({len(train_df)} hrs), Val={len(val_pids)} pts ({len(val_df)} hrs), Test={len(test_pids)} pts ({len(test_df)} hrs)")
    
    # 5. Imputation: fit medians ONLY on train_df
    print("Fitting feature imputation medians strictly on training set...")
    train_medians = train_df[feature_cols].median().fillna(0.0).to_dict()
    
    with open(os.path.join(ARTIFACTS_DIR, "train_medians.json"), "w") as f:
        json.dump(train_medians, f, indent=2)
        
    with open(os.path.join(ARTIFACTS_DIR, "feature_columns.json"), "w") as f:
        json.dump(feature_cols, f, indent=2)
        
    # Fill missing values
    train_df[feature_cols] = train_df[feature_cols].fillna(train_medians)
    val_df[feature_cols] = val_df[feature_cols].fillna(train_medians)
    test_df[feature_cols] = test_df[feature_cols].fillna(train_medians)
    
    # 6. Scaling: fit StandardScaler ONLY on train_df
    print("Fitting StandardScaler strictly on training set...")
    scaler = StandardScaler()
    train_df[feature_cols] = scaler.fit_transform(train_df[feature_cols])
    val_df[feature_cols] = scaler.transform(val_df[feature_cols])
    test_df[feature_cols] = scaler.transform(test_df[feature_cols])
    
    joblib.dump(scaler, os.path.join(ARTIFACTS_DIR, "feature_scaler.pkl"))
    
    # Save processed splits
    train_df.to_csv(os.path.join(PROCESSED_DIR, "train_processed.csv"), index=False)
    val_df.to_csv(os.path.join(PROCESSED_DIR, "val_processed.csv"), index=False)
    test_df.to_csv(os.path.join(PROCESSED_DIR, "test_processed.csv"), index=False)
    
    # Save a slice of raw test patients for dashboard replay
    test_patient_ids = list(test_pids)[:25]
    test_replay_slice = full_df[full_df["patient_id"].isin(test_patient_ids)].copy()
    test_replay_slice.to_csv(os.path.join(PROCESSED_DIR, "test_patient_cohort.csv"), index=False)
    
    print("Data acquisition & feature engineering complete! All splits and scalers saved.")
    return train_df, val_df, test_df

if __name__ == "__main__":
    files = fetch_physionet_cohort(target_patients=350)
    train_df, val_df, test_df = load_and_preprocess_cohort(files)
