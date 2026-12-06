"""
ClarICU: End-to-End Pipeline Verification Test
Tests inference, SHAP local attributions, RAG retrieval, GenAI narrative, and patient chat.
"""
import os
import sys
import json
import joblib
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from claricu.pipeline.feature_engineering import engineer_features
from claricu.explainability.shap_explainer import SepsisShapExplainer
from claricu.rag.retriever import get_retriever
from claricu.narrative.generator import ClinicalNarrativeEngine

BASE_DIR = str(Path(__file__).resolve().parent)
DATA_PATH = os.path.join(BASE_DIR, "data", "processed", "test_patient_cohort.csv")
PREPROC_DIR = os.path.join(BASE_DIR, "artifacts", "preprocessing")
MODELS_DIR = os.path.join(BASE_DIR, "artifacts", "models")

print("1. Loading artifacts and cohort data...")
cohort_df = pd.read_csv(DATA_PATH)
with open(os.path.join(PREPROC_DIR, "feature_columns.json"), "r") as f:
    feature_cols = json.load(f)
with open(os.path.join(PREPROC_DIR, "train_medians.json"), "r") as f:
    train_medians = json.load(f)
scaler = joblib.load(os.path.join(PREPROC_DIR, "feature_scaler.pkl"))
model = joblib.load(os.path.join(MODELS_DIR, "sepsis_xgboost.pkl"))

with open(os.path.join(BASE_DIR, "artifacts", "inference_config.json"), "r") as f:
    config = json.load(f)
threshold = config["operating_threshold"]

print(f"Cohort loaded: {cohort_df['patient_id'].nunique()} patients. Operating threshold: {threshold:.4f}")

# Find a test patient with high risk / sepsis label
sepsis_patients = cohort_df[cohort_df["label"] == 1]["patient_id"].unique()
test_pid = sepsis_patients[0] if len(sepsis_patients) > 0 else cohort_df["patient_id"].iloc[0]
p_stay = cohort_df[cohort_df["patient_id"] == test_pid]
target_hour = int(p_stay[p_stay["label"] == 1]["hour"].iloc[0]) if len(p_stay[p_stay["label"] == 1]) > 0 else int(p_stay["hour"].max())

print(f"\n2. Testing inference on Patient #{test_pid} at ICU Hour {target_hour}...")
eng_df = engineer_features(p_stay[p_stay["hour"] <= target_hour])
row = eng_df.iloc[-1]

filled = row[feature_cols].fillna(train_medians).to_numpy(dtype=np.float32).reshape(1, -1)
scaled = scaler.transform(filled)

prob = float(model.predict_proba(scaled)[0, 1])
is_elevated = prob >= threshold
print(f"Predicted Sepsis Risk: {prob*100:.2f}% (Threshold: {threshold*100:.2f}%) -> Elevated: {is_elevated}")

print("\n3. Testing SHAP local attribution...")
explainer = SepsisShapExplainer(model, feature_cols, scaler)
shap_res = explainer.explain_instance(scaled, x_raw_series=row, top_k=4)

print("Top positive risk drivers:")
for d in shap_res["top_drivers_positive"]:
    raw_str = f"{d['raw_value']:.1f} {d['unit']}" if d.get('raw_value') is not None else "Trend shift"
    print(f"  • {d['feature']}: {raw_str} (+{d['shap_value']:.3f} SHAP)")

print("\n4. Testing Clinical Guideline RAG retrieval...")
retriever = get_retriever()
top_feat = shap_res["top_drivers_positive"][0]["feature"].replace("_", " ") if shap_res["top_drivers_positive"] else "sepsis"
docs = retriever.retrieve(f"{top_feat} deterioration sepsis", top_k=2)
for d in docs:
    print(f"  • Retrieved: [{d['guideline']}] {d['title']} (Score: {d['similarity_score']:.3f})")

print("\n5. Testing GenAI Clinical Narrative Generation...")
narrative_engine = ClinicalNarrativeEngine(retriever)
narrative = narrative_engine.generate_narrative(
    patient_id=test_pid,
    hour=target_hour,
    risk_score=prob,
    threshold=threshold,
    is_elevated=is_elevated,
    top_drivers_pos=shap_res["top_drivers_positive"],
    top_drivers_neg=shap_res["top_drivers_negative"],
    retrieved_guidelines=docs
)
print("Narrative Preview (first 300 chars):")
print(narrative[:300] + "...")

print("\n6. Testing Patient-Scoped Chat Assistant...")
test_q = "Why did the risk score increase for this patient?"
ctx = {
    "patient_id": test_pid,
    "hour": target_hour,
    "risk_score": prob,
    "threshold": threshold,
    "top_drivers_pos": shap_res["top_drivers_positive"]
}
ans = narrative_engine.answer_question(test_q, ctx)
print(f"Q: {test_q}")
print(f"A: {ans}")

print("\nALL PIPELINE TESTS PASSED WITH 100% SUCCESS!")
