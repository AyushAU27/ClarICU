"""
ClarICU: FastAPI Production Backend Server
Serves hourly patient trajectory data, XGBoost predictions, SHAP attributions,
RAG guideline retrieval, GenAI clinical narratives, and patient-scoped interactive chat.
"""
import os
import sys
import json
import joblib
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional, Dict, Any
from dotenv import load_dotenv

# Load environment configuration
env_path = os.path.join(Path(__file__).resolve().parent.parent, ".env")
if os.path.exists(env_path):
    load_dotenv(env_path)

from claricu.explainability.shap_explainer import SepsisShapExplainer
from claricu.rag.retriever import get_retriever
from claricu.narrative.generator import ClinicalNarrativeEngine

app = FastAPI(
    title="ClarICU Clinical Early Warning API",
    description="Explainable, GenAI-Augmented Early Warning System for ICU Sepsis Deterioration",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Paths
BASE_DIR = str(Path(__file__).resolve().parent.parent)
DATA_PATH = os.path.join(BASE_DIR, "data", "processed", "test_patient_cohort.csv")
PREPROC_DIR = os.path.join(BASE_DIR, "artifacts", "preprocessing")
MODELS_DIR = os.path.join(BASE_DIR, "artifacts", "models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

# Global loaded instances
cohort_df = None
feature_cols = None
train_medians = None
scaler = None
model = None
explainer = None
retriever = None
narrative_engine = None
inference_config = None

@app.on_event("startup")
def load_artifacts():
    global cohort_df, feature_cols, train_medians, scaler, model, explainer, retriever, narrative_engine, inference_config
    print("Loading ClarICU backend artifacts...")
    
    # Load patient cohort
    if os.path.exists(DATA_PATH):
        cohort_df = pd.read_csv(DATA_PATH)
        print(f"Loaded patient cohort with {cohort_df['patient_id'].nunique()} patients ({len(cohort_df)} rows).")
        
    # Load preprocessing
    with open(os.path.join(PREPROC_DIR, "feature_columns.json"), "r") as f:
        feature_cols = json.load(f)
        
    with open(os.path.join(PREPROC_DIR, "train_medians.json"), "r") as f:
        train_medians = json.load(f)
        
    scaler = joblib.load(os.path.join(PREPROC_DIR, "feature_scaler.pkl"))
    
    # Load primary prediction model (XGBoost)
    model_path = os.path.join(MODELS_DIR, "sepsis_xgboost.pkl")
    if not os.path.exists(model_path):
        model_path = os.path.join(MODELS_DIR, "best_model.pkl")
    model = joblib.load(model_path)
    
    # Load inference config
    config_path = os.path.join(BASE_DIR, "artifacts", "inference_config.json")
    if os.path.exists(config_path):
        with open(config_path, "r") as f:
            inference_config = json.load(f)
    else:
        inference_config = {"operating_threshold": 0.5, "champion_model": "XGBoost"}
        
    # Initialize engines
    explainer = SepsisShapExplainer(model, feature_cols, scaler)
    retriever = get_retriever()
    narrative_engine = ClinicalNarrativeEngine(retriever)
    print("All ClarICU services initialized successfully.")

# Pydantic Schemas
class PredictRequest(BaseModel):
    patient_id: int
    hour: int

class ChatRequest(BaseModel):
    patient_id: int
    hour: int
    question: str

@app.get("/")
def root():
    return {
        "system": "ClarICU: Explainable GenAI-Augmented ICU Early Warning System",
        "status": "online",
        "champion_model": inference_config.get("champion_model", "XGBoost") if inference_config else "XGBoost",
        "operating_threshold": inference_config.get("operating_threshold", 0.5) if inference_config else 0.5
    }

@app.get("/patients")
def list_patients():
    if cohort_df is None:
        raise HTTPException(status_code=500, detail="Cohort data not loaded.")
    summary = []
    for pid, group in cohort_df.groupby("patient_id"):
        summary.append({
            "patient_id": int(pid),
            "total_hours": int(len(group)),
            "max_hour": int(group["hour"].max()),
            "developed_sepsis": bool(group["label"].max() == 1),
            "sepsis_onset_hour": int(group[group["label"] == 1]["hour"].min()) if group["label"].max() == 1 else None
        })
    return summary

@app.get("/patient/{patient_id}/trajectory")
def get_trajectory(patient_id: int):
    if cohort_df is None:
        raise HTTPException(status_code=500, detail="Cohort data not loaded.")
    p_data = cohort_df[cohort_df["patient_id"] == patient_id].sort_values("hour")
    if len(p_data) == 0:
        raise HTTPException(status_code=404, detail=f"Patient {patient_id} not found.")
    
    records = p_data.replace({np.nan: None}).to_dict(orient="records")
    return {
        "patient_id": patient_id,
        "hours_count": len(records),
        "developed_sepsis": bool(p_data["label"].max() == 1),
        "history": records
    }

def compute_prediction_for_hour(patient_id: int, hour: int):
    p_data = cohort_df[(cohort_df["patient_id"] == patient_id) & (cohort_df["hour"] <= hour)].sort_values("hour")
    if len(p_data) == 0:
        raise HTTPException(status_code=404, detail="No patient observations found for given hour.")
    
    # Feature engineering for this patient stay
    from claricu.pipeline.feature_engineering import engineer_features
    eng_df = engineer_features(p_data)
    current_row = eng_df[eng_df["hour"] == hour].iloc[-1]
    
    # Extract features, fill medians, scale
    raw_feats = current_row[feature_cols].copy()
    filled_feats = raw_feats.fillna(train_medians).to_numpy(dtype=np.float32).reshape(1, -1)
    scaled_feats = scaler.transform(filled_feats)
    
    prob = float(model.predict_proba(scaled_feats)[0, 1])
    thresh = float(inference_config.get("operating_threshold", 0.5))
    is_elevated = bool(prob >= thresh)
    
    # SHAP local attribution
    shap_res = explainer.explain_instance(scaled_feats, x_raw_series=current_row, top_k=6)
    
    return {
        "patient_id": patient_id,
        "hour": hour,
        "risk_score": prob,
        "threshold": thresh,
        "is_elevated": is_elevated,
        "status": "ELEVATED RISK" if is_elevated else "LOW RISK",
        "top_drivers_positive": shap_res["top_drivers_positive"],
        "top_drivers_negative": shap_res["top_drivers_negative"],
        "raw_vitals": {k: float(current_row[k]) if k in current_row and pd.notna(current_row[k]) else None for k in ["heart_rate", "spo2", "temp", "sbp", "map_bp", "resp_rate", "lactate", "wbc", "creatinine"]}
    }

@app.post("/predict")
def predict_endpoint(req: PredictRequest):
    return compute_prediction_for_hour(req.patient_id, req.hour)

@app.post("/explain")
def explain_endpoint(req: PredictRequest):
    pred = compute_prediction_for_hour(req.patient_id, req.hour)
    
    # Build clinical query for RAG
    query_terms = [d["feature"].replace("_", " ") for d in pred["top_drivers_positive"][:3]]
    query_str = " ".join(query_terms) if query_terms else "sepsis organ dysfunction deterioration"
    
    retrieved = retriever.retrieve(query_str, top_k=2)
    
    narrative = narrative_engine.generate_narrative(
        patient_id=pred["patient_id"],
        hour=pred["hour"],
        risk_score=pred["risk_score"],
        threshold=pred["threshold"],
        is_elevated=pred["is_elevated"],
        top_drivers_pos=pred["top_drivers_positive"],
        top_drivers_neg=pred["top_drivers_negative"],
        retrieved_guidelines=retrieved
    )
    
    return {
        "prediction": pred,
        "retrieved_guidelines": retrieved,
        "clinical_narrative": narrative
    }

@app.post("/chat")
def chat_endpoint(req: ChatRequest):
    pred = compute_prediction_for_hour(req.patient_id, req.hour)
    context = {
        "patient_id": req.patient_id,
        "hour": req.hour,
        "risk_score": pred["risk_score"],
        "threshold": pred["threshold"],
        "top_drivers_pos": pred["top_drivers_positive"]
    }
    answer = narrative_engine.answer_question(req.question, context)
    return {
        "question": req.question,
        "answer": answer,
        "patient_id": req.patient_id,
        "hour": req.hour
    }

@app.get("/metrics")
def get_metrics():
    metrics_path = os.path.join(RESULTS_DIR, "model_metrics.json")
    if os.path.exists(metrics_path):
        with open(metrics_path, "r") as f:
            return json.load(f)
    return {"message": "Metrics not yet generated."}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
