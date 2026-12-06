import os
import glob
import pandas as pd
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from claricu.pipeline.feature_engineering import RAW_VITAL_MAP

PROJECT_DIR = Path(__file__).resolve().parent.parent
raw_dir = str(PROJECT_DIR / "data" / "raw_psv")
files = glob.glob(os.path.join(raw_dir, "*.psv"))
files.sort()

records = []
for f in files:
    base_name = os.path.basename(f)
    pid_str = base_name.split(".")[0].lstrip("p")
    pid = int(pid_str) if pid_str else 0
    df = pd.read_csv(f, sep="|")
    df = df.rename(columns=RAW_VITAL_MAP)
    df["patient_id"] = pid
    df["hour"] = range(len(df))
    df["label"] = df["SepsisLabel"].astype("int8") if "SepsisLabel" in df else 0
    records.append(df)

all_df = pd.concat(records, ignore_index=True)
out_csv = str(PROJECT_DIR / "data" / "processed" / "all_patients_cohort.csv")
all_df.to_csv(out_csv, index=False)

sepsis_pids = all_df[all_df["label"] == 1]["patient_id"].unique()
print(f"Saved all {all_df['patient_id'].nunique()} patients ({len(all_df)} rows) to all_patients_cohort.csv!")
print(f"Total Sepsis Patients: {len(sepsis_pids)}: {list(sepsis_pids)[:15]}")
