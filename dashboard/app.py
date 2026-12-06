"""
ClarICU — Explainable AI Early Warning System for ICU Deterioration
Interactive Streamlit Clinical Dashboard (PhysioNet CinC 2019 Cohort)

Features:
- Full 350-patient cohort selection with instant Patient ID search and Sepsis/Stable filtering
- Comprehensive Clinical Observations & Features Preview (HR, SBP/DBP, MAP, Resp, SpO2, Temp, Lactate, WBC, Creatinine)
- Pixel-perfect TreeSHAP Attribution Cards matching user dark specification
- Hourly Risk Trajectory Plot with operating alert threshold
- Grounded Clinical Narrative & Guideline Citations (Sepsis-3, SOFA, NEWS2)
- Clinical AI Conversational Assistant Agent tab
- Publication-Ready Multi-Model Benchmark Suite without raw code clutter
- Clinical Guidelines Knowledge Governance tab
"""

import os
import sys
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
CLARICU_ROOT = os.path.join(str(PROJECT_ROOT), "claricu")

# Offline mode for Hugging Face
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from claricu.pipeline.feature_engineering import engineer_features, RAW_COLS
from claricu.explainability.shap_explainer import SepsisShapExplainer
from claricu.rag.retriever import get_retriever
from claricu.narrative.generator import ClinicalNarrativeEngine

# Streamlit Page Config
st.set_page_config(
    page_title="ClarICU: ICU Deterioration Warning System",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Global Custom CSS
st.markdown("""
<style>
    /* Global Styles */
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
        max-width: 1380px;
    }
    
    /* Brand Header */
    .brand-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 16px 22px;
        background: linear-gradient(135deg, #0F172A 0%, #1E293B 100%);
        border-radius: 12px;
        color: #FFFFFF;
        margin-bottom: 1.2rem;
        box-shadow: 0 4px 12px rgba(15, 23, 42, 0.15);
    }
    .brand-title {
        font-size: 1.6rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        display: flex;
        align-items: center;
        gap: 10px;
    }
    .brand-badge {
        font-size: 0.72rem;
        font-weight: 700;
        padding: 3px 8px;
        border-radius: 6px;
        background: #2563EB;
        color: #FFFFFF;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .brand-sub {
        font-size: 0.85rem;
        color: #94A3B8;
        margin-top: 3px;
    }

    /* Cards & Section Headings (High Contrast Dark Theme) */
    .claricu-card {
        background: #111827;
        border: 1px solid #1F2937;
        border-radius: 10px;
        padding: 16px;
        box-shadow: 0 1px 3px rgba(0,0,0,0.2);
        margin-bottom: 1rem;
    }
    .card-heading {
        font-size: 1.15rem;
        font-weight: 800;
        color: #FFFFFF !important;
        margin-bottom: 4px;
        display: flex;
        align-items: center;
        gap: 6px;
        letter-spacing: -0.01em;
    }
    .card-caption {
        font-size: 0.86rem;
        color: #94A3B8 !important;
        margin-bottom: 12px;
        font-weight: 500;
    }

    /* Alert Banners (Vibrant Contrast) */
    .alert-banner-danger {
        background: rgba(127, 29, 29, 0.3);
        border: 1px solid rgba(239, 68, 68, 0.5);
        border-left: 6px solid #EF4444;
        border-radius: 10px;
        padding: 16px 20px;
        margin-bottom: 1.2rem;
    }
    .alert-banner-stable {
        background: rgba(6, 78, 59, 0.3);
        border: 1px solid rgba(16, 185, 129, 0.5);
        border-left: 6px solid #10B981;
        border-radius: 10px;
        padding: 16px 20px;
        margin-bottom: 1.2rem;
    }
    .meter-container {
        width: 100%;
        background-color: #1F2937;
        height: 10px;
        border-radius: 5px;
        overflow: hidden;
        margin-top: 10px;
    }
    .meter-fill-red {
        background-color: #EF4444;
        height: 100%;
    }
    .meter-fill-green {
        background-color: #10B981;
        height: 100%;
    }

    /* Custom Metric Pill (Dark Theme) */
    .metric-pill {
        background: #111827;
        border: 1px solid #1F2937;
        border-radius: 8px;
        padding: 10px 12px;
        text-align: center;
    }
    .metric-label {
        font-size: 0.72rem;
        font-weight: 700;
        color: #94A3B8;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .metric-val {
        font-size: 1.25rem;
        font-weight: 800;
        color: #F8FAFC;
        margin: 2px 0;
    }
    .metric-norm {
        font-size: 0.68rem;
        color: #64748B;
    }

    /* Tabs Styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background-color: #111827;
        border: 1px solid #1F2937;
        padding: 6px;
        border-radius: 10px;
        margin-bottom: 1.2rem;
    }
    .stTabs [data-baseweb="tab"] {
        height: 40px;
        border-radius: 8px;
        font-weight: 600;
        font-size: 0.88rem;
        color: #94A3B8;
        border: none;
        background-color: transparent;
        padding: 0 18px;
    }
    .stTabs [aria-selected="true"] {
        background-color: #1E293B !important;
        color: #FFFFFF !important;
        box-shadow: 0 1px 4px rgba(0,0,0,0.3);
    }
</style>
""", unsafe_allow_html=True)

# Directory Paths
DATA_DIR = os.path.join(CLARICU_ROOT, "data", "processed")
ALL_COHORT_PATH = os.path.join(DATA_DIR, "all_patients_cohort.csv")
TEST_COHORT_PATH = os.path.join(DATA_DIR, "test_patient_cohort.csv")
PREPROC_DIR = os.path.join(CLARICU_ROOT, "artifacts", "preprocessing")
MODELS_DIR = os.path.join(CLARICU_ROOT, "artifacts", "models")
RESULTS_DIR = os.path.join(CLARICU_ROOT, "results")
FIG_DIR = os.path.join(RESULTS_DIR, "figures")

@st.cache_resource
def load_claricu_resources():
    # Load all 350 patients if available, else test cohort
    if os.path.exists(ALL_COHORT_PATH):
        cohort_df = pd.read_csv(ALL_COHORT_PATH)
    else:
        cohort_df = pd.read_csv(TEST_COHORT_PATH)
        
    with open(os.path.join(PREPROC_DIR, "feature_columns.json"), "r") as f:
        feature_cols = json.load(f)
    with open(os.path.join(PREPROC_DIR, "train_medians.json"), "r") as f:
        train_medians = json.load(f)
    scaler = joblib.load(os.path.join(PREPROC_DIR, "feature_scaler.pkl"))
    
    model_path = os.path.join(MODELS_DIR, "sepsis_xgboost.pkl")
    if not os.path.exists(model_path):
        model_path = os.path.join(MODELS_DIR, "best_model.pkl")
    model = joblib.load(model_path)
    
    config_path = os.path.join(CLARICU_ROOT, "artifacts", "inference_config.json")
    with open(config_path, "r") as f:
        inference_config = json.load(f)
        
    explainer = SepsisShapExplainer(model, feature_cols, scaler)
    retriever = get_retriever()
    narrative_engine = ClinicalNarrativeEngine(retriever)
    
    return cohort_df, feature_cols, train_medians, scaler, model, explainer, retriever, narrative_engine, inference_config

cohort_df, feature_cols, train_medians, scaler, model, explainer, retriever, narrative_engine, inference_config = load_claricu_resources()

# Brand Header
st.markdown("""
<div class="brand-header">
    <div>
        <div class="brand-title">
            🏥 ClarICU 
            <span class="brand-badge">Clinical Early Warning Terminal</span>
        </div>
        <div class="brand-sub">Explainable ICU Sepsis Risk Forecasting · XGBoost + TreeSHAP + Clinical Guideline RAG</div>
    </div>
    <div style="text-align: right;">
        <span style="font-size: 0.82rem; color: #94A3B8;">Champion Model: <b style="color: #60A5FA;">Weighted XGBoost</b> (AUROC: <b>0.8203</b>)</span><br>
        <span style="font-size: 0.78rem; color: #38BDF8; font-weight: 600;">Operating Decision Cutoff: 8.73% · Lead Time: ~6h</span>
    </div>
</div>
""", unsafe_allow_html=True)

# Main Navigation Tabs
tab_terminal, tab_agent, tab_benchmarks, tab_guidelines = st.tabs([
    "🖥️ Clinical Terminal (Input & Risk Prediction)",
    "💬 Clinical AI Assistant & Agent",
    "📊 Model Benchmark Suite & Paper Metrics",
    "📚 Clinical Guidelines & Governance (RAG)"
])

# Initialize session state for analysis results
if "last_analysis" not in st.session_state:
    st.session_state.last_analysis = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

def render_screenshot_shap_cards(top_drivers_pos, top_drivers_neg):
    """
    Renders custom dark SHAP attribution cards with progress bars exactly as in the user screenshot.
    """
    all_drivers = top_drivers_pos + top_drivers_neg
    max_val = max([abs(d["shap_value"]) for d in all_drivers]) if all_drivers else 1.0
    max_val = max(max_val, 0.001)

    cards_html = (
        '<div style="background: #090A0F; border: 1px solid #1E202B; border-radius: 12px; padding: 16px; font-family: -apple-system, BlinkMacSystemFont, \'Segoe UI\', Roboto, sans-serif;">'
        '<div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px;">'
        '<div style="font-size: 0.86rem; font-weight: 700; color: #F1F5F9; letter-spacing: 0.03em;">'
        '🔍 SHAP ATTRIBUTION (WHY THIS SCORE?)'
        '</div>'
        '<div style="font-size: 0.75rem; color: #71717A;">'
        'TreeSHAP Log-Odds'
        '</div>'
        '</div>'
        '<div style="display: flex; flex-direction: column; gap: 9px;">'
    )

    for d in top_drivers_pos:
        name = d["feature"].replace("_", " ").title()
        val = d["shap_value"]
        pct = min(max(abs(val) / max_val * 100, 8), 100)
        cards_html += (
            f'<div style="background: #11121A; border: 1px solid rgba(239, 68, 68, 0.35); border-radius: 8px; padding: 10px 14px;">'
            f'<div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px;">'
            f'<span style="color: #F87171; font-size: 0.85rem; font-weight: 600;">↑ {name}</span>'
            f'<span style="color: #EF4444; font-size: 0.85rem; font-weight: 700;">+{val:.3f} SHAP</span>'
            f'</div>'
            f'<div style="background: #232533; height: 6px; border-radius: 999px; overflow: hidden;">'
            f'<div style="background: #EF4444; height: 100%; width: {pct:.1f}%; border-radius: 999px;"></div>'
            f'</div>'
            f'</div>'
        )

    for d in top_drivers_neg:
        name = d["feature"].replace("_", " ").title()
        val = d["shap_value"]
        pct = min(max(abs(val) / max_val * 100, 8), 100)
        cards_html += (
            f'<div style="background: #11121A; border: 1px solid rgba(59, 130, 246, 0.35); border-radius: 8px; padding: 10px 14px;">'
            f'<div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px;">'
            f'<span style="color: #60A5FA; font-size: 0.85rem; font-weight: 600;">↓ {name}</span>'
            f'<span style="color: #3B82F6; font-size: 0.85rem; font-weight: 700;">{val:.2f} SHAP</span>'
            f'</div>'
            f'<div style="background: #232533; height: 6px; border-radius: 999px; overflow: hidden;">'
            f'<div style="background: #3B82F6; height: 100%; width: {pct:.1f}%; border-radius: 999px;"></div>'
            f'</div>'
            f'</div>'
        )

    cards_html += '</div></div>'
    return cards_html

# =============================================================================
# TAB 1: CLINICAL TERMINAL (INPUT FIRST, THEN RESULTS)
# =============================================================================
with tab_terminal:
    st.markdown("""
    <div class="card-heading">1. Patient Case Selection & Clinical Observations Input</div>
    <div class="card-caption">Select an ICU patient trajectory across all 350 PhysioNet records or enter custom vitals, then click <b>'Analyze Deterioration Risk'</b> to trigger the prediction and SHAP engine.</div>
    """, unsafe_allow_html=True)

    input_mode = st.radio(
        "Observation Input Mode",
        ["Select Historical PhysioNet ICU Patient Stay", "Manual Clinical Vitals Input"],
        horizontal=True
    )

    if input_mode == "Select Historical PhysioNet ICU Patient Stay":
        all_pids = sorted(cohort_df["patient_id"].unique().tolist())
        sepsis_pids = sorted(cohort_df[cohort_df["label"] == 1]["patient_id"].unique().tolist())
        control_pids = sorted(list(set(all_pids) - set(sepsis_pids)))
        
        # Filter cohort options
        f_col1, f_col2, f_col3, f_btn = st.columns([1.5, 2.5, 2, 1.3])
        
        with f_col1:
            filter_type = st.selectbox(
                "Filter Cohort",
                [f"All Patients ({len(all_pids)})", f"Sepsis Cases Only ({len(sepsis_pids)})", f"Stable Non-Sepsis ({len(control_pids)})"]
            )
            
        if "Sepsis Cases" in filter_type:
            filtered_pids = sepsis_pids
        elif "Stable Non-Sepsis" in filter_type:
            filtered_pids = control_pids
        else:
            filtered_pids = all_pids
            
        p_labels = {}
        for pid in filtered_pids:
            p_sub = cohort_df[cohort_df["patient_id"] == pid]
            has_sepsis = bool(p_sub["label"].max() == 1)
            status_str = "🚨 Sepsis Positive" if has_sepsis else "✅ Stable Control"
            p_labels[pid] = f"Patient #{pid:06d} ({len(p_sub)}h Stay · {status_str})"

        with f_col2:
            default_pid = 177 if 177 in filtered_pids else filtered_pids[0]
            default_idx = filtered_pids.index(default_pid)
            selected_pid = st.selectbox("Select ICU Patient Case", filtered_pids, index=default_idx, format_func=lambda x: p_labels[x])

        p_stay = cohort_df[cohort_df["patient_id"] == selected_pid].sort_values("hour").copy()
        
        # Robust forward/back-fill within patient stay, then fall back to training medians for completely unmeasured labs
        p_stay[RAW_COLS] = p_stay[RAW_COLS].ffill().bfill()
        for col in RAW_COLS:
            if col in train_medians and p_stay[col].isna().any():
                p_stay[col] = p_stay[col].fillna(train_medians[col])
        
        max_h = int(p_stay["hour"].max())
        sepsis_onset = int(p_stay[p_stay["label"] == 1]["hour"].min()) if p_stay["label"].max() == 1 else None

        with f_col3:
            default_h = sepsis_onset if sepsis_onset is not None else min(12, max_h)
            default_h = min(default_h, max_h)
            selected_hour = st.slider("ICU Observation Hour", 0, max_h, default_h, help="Slide forward/backward in ICU stay hours to replay deterioration.")

        with f_btn:
            st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
            analyze_clicked = st.button("🔍 Analyze Risk", type="primary", use_container_width=True)

        # Run inference on button or initial load
        if analyze_clicked or st.session_state.last_analysis is None or st.session_state.last_analysis.get("pid") != selected_pid or st.session_state.last_analysis.get("hour") != selected_hour:
            with st.spinner("Processing 92 features and computing SHAP attributions..."):
                sub_stay = p_stay[p_stay["hour"] <= selected_hour].copy()
                eng = engineer_features(sub_stay)
                curr_row = eng[eng["hour"] == selected_hour].iloc[-1]
                
                filled = curr_row[feature_cols].fillna(train_medians).to_numpy(dtype=np.float32).reshape(1, -1)
                scaled = scaler.transform(filled)
                
                prob = float(model.predict_proba(scaled)[0, 1])
                thresh = float(inference_config.get("operating_threshold", 0.0873))
                is_elevated = prob >= thresh
                
                shap_res = explainer.explain_instance(scaled, x_raw_series=curr_row, top_k=5)
                
                # Trajectory calculation
                all_eng = engineer_features(p_stay)
                all_filled = all_eng[feature_cols].fillna(train_medians).to_numpy(dtype=np.float32)
                all_scaled = scaler.transform(all_filled)
                all_probs = model.predict_proba(all_scaled)[:, 1]
                
                # RAG retrieval
                top_driver = shap_res["top_drivers_positive"][0]["feature"].replace("_", " ") if shap_res["top_drivers_positive"] else "sepsis"
                guidelines = retriever.retrieve(f"{top_driver} sepsis organ dysfunction", top_k=2)
                
                narrative = narrative_engine.generate_narrative(
                    patient_id=selected_pid,
                    hour=selected_hour,
                    risk_score=prob,
                    threshold=thresh,
                    is_elevated=is_elevated,
                    top_drivers_pos=shap_res["top_drivers_positive"],
                    top_drivers_neg=shap_res["top_drivers_negative"],
                    retrieved_guidelines=guidelines
                )
                
                # Helper for fallback defaults
                def get_vital(col_name, default_val):
                    v = curr_row.get(col_name)
                    if pd.notna(v):
                        return float(v)
                    v_med = train_medians.get(col_name)
                    return float(v_med) if v_med is not None else float(default_val)

                st.session_state.last_analysis = {
                    "mode": "patient",
                    "pid": selected_pid,
                    "hour": selected_hour,
                    "prob": prob,
                    "thresh": thresh,
                    "is_elevated": is_elevated,
                    "vitals": {
                        "hr": get_vital("heart_rate", 92.0),
                        "sbp": get_vital("sbp", 118.0),
                        "dbp": get_vital("dbp", 72.0),
                        "map": get_vital("map_bp", 82.0),
                        "resp": get_vital("resp_rate", 20.0),
                        "lactate": get_vital("lactate", 1.8),
                        "spo2": get_vital("spo2", 97.0),
                        "temp": get_vital("temp", 37.1),
                        "wbc": get_vital("wbc", 10.5),
                        "creatinine": get_vital("creatinine", 1.0)
                    },
                    "shap": shap_res,
                    "narrative": narrative,
                    "guidelines": guidelines,
                    "all_hours": p_stay["hour"].tolist(),
                    "all_probs": all_probs.tolist()
                }

    else:
        # Manual Vitals Input with 1-Click Scenario Presets
        st.markdown("##### ⚡ Quick Clinical Scenario Presets:")
        pr_col1, pr_col2 = st.columns(2)
        with pr_col1:
            if st.button("🚨 Load Severe Sepsis Deterioration Scenario (High Risk ~84%)", use_container_width=True):
                st.session_state.m_hr = 120.0
                st.session_state.m_spo2 = 97.0
                st.session_state.m_sbp = 138.0
                st.session_state.m_dbp = 85.0
                st.session_state.m_map = 106.0
                st.session_state.m_temp = 38.6
                st.session_state.m_resp = 32.0
                st.session_state.m_wbc = 14.4
                st.session_state.m_lactate = 2.2
                st.session_state.m_hour = 80
                st.rerun()
        with pr_col2:
            if st.button("✅ Load Clinically Stable Recovery Scenario (Low Risk ~1%)", use_container_width=True):
                st.session_state.m_hr = 74.0
                st.session_state.m_spo2 = 99.0
                st.session_state.m_sbp = 118.0
                st.session_state.m_dbp = 72.0
                st.session_state.m_map = 84.0
                st.session_state.m_temp = 36.8
                st.session_state.m_resp = 15.0
                st.session_state.m_wbc = 6.8
                st.session_state.m_lactate = 1.0
                st.session_state.m_hour = 12
                st.rerun()

        # Initialize defaults in session state
        st.session_state.setdefault("m_hr", 120.0)
        st.session_state.setdefault("m_spo2", 97.0)
        st.session_state.setdefault("m_sbp", 138.0)
        st.session_state.setdefault("m_dbp", 85.0)
        st.session_state.setdefault("m_map", 106.0)
        st.session_state.setdefault("m_temp", 38.6)
        st.session_state.setdefault("m_resp", 32.0)
        st.session_state.setdefault("m_wbc", 14.4)
        st.session_state.setdefault("m_lactate", 2.2)
        st.session_state.setdefault("m_hour", 80)

        st.markdown("##### Enter Current Patient Physiological Observations:")
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            m_hr = st.number_input("Heart Rate (bpm)", min_value=30.0, max_value=220.0, value=float(st.session_state.m_hr))
            m_spo2 = st.number_input("SpO2 (%)", min_value=50.0, max_value=100.0, value=float(st.session_state.m_spo2))
        with c2:
            m_sbp = st.number_input("Systolic BP (mmHg)", min_value=30.0, max_value=260.0, value=float(st.session_state.m_sbp))
            m_dbp = st.number_input("Diastolic BP (mmHg)", min_value=20.0, max_value=160.0, value=float(st.session_state.m_dbp))
            m_map = (m_sbp + 2.0 * m_dbp) / 3.0
        with c3:
            m_resp = st.number_input("Resp Rate (breaths/min)", min_value=6.0, max_value=60.0, value=float(st.session_state.m_resp))
            m_temp = st.number_input("Temperature (°C)", min_value=32.0, max_value=43.0, value=float(st.session_state.m_temp))
        with c4:
            m_lactate = st.number_input("Serum Lactate (mmol/L)", min_value=0.1, max_value=30.0, value=float(st.session_state.m_lactate))
            m_wbc = st.number_input("WBC (x10³/µL)", min_value=0.5, max_value=80.0, value=float(st.session_state.m_wbc))
            m_hour = st.number_input("ICU Length of Stay (Hours)", min_value=1, max_value=350, value=int(st.session_state.m_hour))
            
        manual_analyze = st.button("🔍 Analyze Custom Patient Vitals", type="primary", use_container_width=True)

        if manual_analyze or (st.session_state.last_analysis and st.session_state.last_analysis.get("mode") == "manual"):
            with st.spinner("Simulating clinical sequence and evaluating XGBoost model..."):
                custom_df = pd.DataFrame([{
                    "patient_id": 999,
                    "hour": m_hour,
                    "heart_rate": m_hr,
                    "spo2": m_spo2,
                    "temp": m_temp,
                    "sbp": m_sbp,
                    "map_bp": m_map,
                    "dbp": m_dbp,
                    "resp_rate": m_resp,
                    "wbc": m_wbc,
                    "lactate": m_lactate,
                    "creatinine": 1.2
                }])
                eng_c = engineer_features(custom_df)
                c_row = eng_c.iloc[0]
                c_filled = c_row[feature_cols].fillna(train_medians).to_numpy(dtype=np.float32).reshape(1, -1)
                c_scaled = scaler.transform(c_filled)
                
                prob = float(model.predict_proba(c_scaled)[0, 1])
                thresh = float(inference_config.get("operating_threshold", 0.0873))
                is_elevated = prob >= thresh
                shap_res = explainer.explain_instance(c_scaled, x_raw_series=c_row, top_k=5)
                guidelines = retriever.retrieve("lactate tachycardia hypotension tachypnea", top_k=2)
                
                narrative = narrative_engine.generate_narrative(
                    patient_id="Custom",
                    hour=m_hour,
                    risk_score=prob,
                    threshold=thresh,
                    is_elevated=is_elevated,
                    top_drivers_pos=shap_res["top_drivers_positive"],
                    top_drivers_neg=shap_res["top_drivers_negative"],
                    retrieved_guidelines=guidelines
                )
                
                st.session_state.last_analysis = {
                    "mode": "manual",
                    "pid": "Custom",
                    "hour": m_hour,
                    "prob": prob,
                    "thresh": thresh,
                    "is_elevated": is_elevated,
                    "vitals": {
                        "hr": m_hr, "sbp": m_sbp, "dbp": m_dbp, "map": m_map,
                        "resp": m_resp, "lactate": m_lactate, "spo2": m_spo2, "temp": m_temp,
                        "wbc": m_wbc, "creatinine": 1.2
                    },
                    "shap": shap_res,
                    "narrative": narrative,
                    "guidelines": guidelines,
                    "all_hours": None,
                    "all_probs": None
                }

    st.markdown("---")

    # =========================================================================
    # DISPLAY OUTPUTS ONLY AFTER INPUT
    # =========================================================================
    res = st.session_state.last_analysis
    if res is not None:
        st.markdown("<div class='card-heading'>2. Early Warning Analysis & Model Outputs</div>", unsafe_allow_html=True)
        
        # Alert Banner
        if res["is_elevated"]:
            st.markdown(f"""
            <div class="alert-banner-danger">
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <div>
                        <span style="background:#DC2626; color:#FFF; font-size:0.75rem; font-weight:700; padding:4px 10px; border-radius:6px; letter-spacing:0.04em;">
                            🚨 CRITICAL SEPSIS DETERIORATION ALERT
                        </span>
                        <h3 style="margin:10px 0 3px 0; color:#F87171; font-size:1.25rem; font-weight:800;">
                            Patient #{res['pid']} at Hour {res['hour']} — Sepsis Risk Exceeds Clinical Decision Cutoff
                        </h3>
                        <p style="margin:0; font-size:0.88rem; color:#FECACA;">
                            Predicted deterioration probability: <b>{res['prob']*100:.1f}%</b> (Validated Operating Cutoff: <b>{res['thresh']*100:.1f}%</b>). Immediate clinical review recommended.
                        </p>
                    </div>
                    <div style="text-align:right;">
                        <span style="font-size:2.4rem; font-weight:800; color:#EF4444;">{res['prob']*100:.1f}%</span><br>
                        <span style="font-size:0.75rem; color:#FCA5A5; font-weight:700; text-transform:uppercase;">Sepsis Probability</span>
                    </div>
                </div>
                <div class="meter-container"><div class="meter-fill-red" style="width: {min(res['prob']*100, 100):.1f}%;"></div></div>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="alert-banner-stable">
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <div>
                        <span style="background:#059669; color:#FFF; font-size:0.75rem; font-weight:700; padding:4px 10px; border-radius:6px; letter-spacing:0.04em;">
                            ✅ PHYSIOLOGICALLY STABLE — LOW DETERIORATION RISK
                        </span>
                        <h3 style="margin:10px 0 3px 0; color:#34D399; font-size:1.25rem; font-weight:800;">
                            Patient #{res['pid']} at Hour {res['hour']} — Hemodynamics Within Compensated Baseline
                        </h3>
                        <p style="margin:0; font-size:0.88rem; color:#A7F3D0;">
                            Predicted deterioration probability: <b>{res['prob']*100:.1f}%</b> (Below operating alert cutoff of {res['thresh']*100:.1f}%).
                        </p>
                    </div>
                    <div style="text-align:right;">
                        <span style="font-size:2.4rem; font-weight:800; color:#10B981;">{res['prob']*100:.1f}%</span><br>
                        <span style="font-size:0.75rem; color:#6EE7B7; font-weight:700; text-transform:uppercase;">Sepsis Probability</span>
                    </div>
                </div>
                <div class="meter-container"><div class="meter-fill-green" style="width: {min(res['prob']*100, 100):.1f}%;"></div></div>
            </div>
            """, unsafe_allow_html=True)

        # ---------------------------------------------------------------------
        # COMPLETE FEATURES PREVIEW & CLINICAL VITALS GRID (NEVER BLANK)
        # ---------------------------------------------------------------------
        v = res["vitals"]
        st.markdown(f"##### 🩺 Clinical Observations & Features Preview (Patient #{res['pid']} · Hour {res['hour']})")
        
        # Row 1: Primary Hemodynamics & Gas Exchange
        col_v1, col_v2, col_v3, col_v4, col_v5 = st.columns(5)
        with col_v1:
            st.markdown(f"""
            <div class="metric-pill">
                <div class="metric-label">Heart Rate</div>
                <div class="metric-val" style="color: {'#EF4444' if v['hr']>100 or v['hr']<60 else '#F8FAFC'};">{v['hr']:.0f} <span style="font-size:0.8rem; font-weight:500;">bpm</span></div>
                <div class="metric-norm">Normal: 60–100 bpm</div>
            </div>
            """, unsafe_allow_html=True)
        with col_v2:
            st.markdown(f"""
            <div class="metric-pill">
                <div class="metric-label">Blood Pressure</div>
                <div class="metric-val" style="color: {'#EF4444' if v['sbp']<90 else '#F8FAFC'};">{v['sbp']:.0f}/{v['dbp']:.0f} <span style="font-size:0.8rem; font-weight:500;">mmHg</span></div>
                <div class="metric-norm">Systolic / Diastolic</div>
            </div>
            """, unsafe_allow_html=True)
        with col_v3:
            st.markdown(f"""
            <div class="metric-pill">
                <div class="metric-label">Mean Art. BP (MAP)</div>
                <div class="metric-val" style="color: {'#EF4444' if v['map']<65 else '#F8FAFC'};">{v['map']:.0f} <span style="font-size:0.8rem; font-weight:500;">mmHg</span></div>
                <div class="metric-norm">Normal: 70–105 mmHg</div>
            </div>
            """, unsafe_allow_html=True)
        with col_v4:
            st.markdown(f"""
            <div class="metric-pill">
                <div class="metric-label">Respiration Rate</div>
                <div class="metric-val" style="color: {'#EF4444' if v['resp']>22 else '#F8FAFC'};">{v['resp']:.0f} <span style="font-size:0.8rem; font-weight:500;">/min</span></div>
                <div class="metric-norm">Normal: 12–20 /min</div>
            </div>
            """, unsafe_allow_html=True)
        with col_v5:
            st.markdown(f"""
            <div class="metric-pill">
                <div class="metric-label">Pulse Ox (SpO2)</div>
                <div class="metric-val" style="color: {'#EF4444' if v['spo2']<92 else '#F8FAFC'};">{v['spo2']:.0f}<span style="font-size:0.8rem; font-weight:500;">%</span></div>
                <div class="metric-norm">Normal: 95–100%</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("<div style='height: 6px;'></div>", unsafe_allow_html=True)

        # Row 2: Labs, Temperature & ICU Length of Stay
        col_v6, col_v7, col_v8, col_v9, col_v10 = st.columns(5)
        with col_v6:
            st.markdown(f"""
            <div class="metric-pill">
                <div class="metric-label">Body Temp</div>
                <div class="metric-val" style="color: {'#EF4444' if v['temp']>38.0 or v['temp']<36.0 else '#F8FAFC'};">{v['temp']:.1f} <span style="font-size:0.8rem; font-weight:500;">°C</span></div>
                <div class="metric-norm">Normal: 36.5–37.5 °C</div>
            </div>
            """, unsafe_allow_html=True)
        with col_v7:
            st.markdown(f"""
            <div class="metric-pill">
                <div class="metric-label">Serum Lactate</div>
                <div class="metric-val" style="color: {'#EF4444' if v['lactate']>2.0 else '#F8FAFC'};">{v['lactate']:.2f} <span style="font-size:0.8rem; font-weight:500;">mmol/L</span></div>
                <div class="metric-norm">Normal: 0.5–2.0 mmol/L</div>
            </div>
            """, unsafe_allow_html=True)
        with col_v8:
            st.markdown(f"""
            <div class="metric-pill">
                <div class="metric-label">White Blood Cells</div>
                <div class="metric-val" style="color: {'#EF4444' if v['wbc']>12.0 or v['wbc']<4.0 else '#F8FAFC'};">{v['wbc']:.1f} <span style="font-size:0.8rem; font-weight:500;">k/µL</span></div>
                <div class="metric-norm">Normal: 4.5–11.0 k/µL</div>
            </div>
            """, unsafe_allow_html=True)
        with col_v9:
            st.markdown(f"""
            <div class="metric-pill">
                <div class="metric-label">Creatinine</div>
                <div class="metric-val" style="color: {'#EF4444' if v['creatinine']>1.3 else '#F8FAFC'};">{v['creatinine']:.2f} <span style="font-size:0.8rem; font-weight:500;">mg/dL</span></div>
                <div class="metric-norm">Normal: 0.7–1.3 mg/dL</div>
            </div>
            """, unsafe_allow_html=True)
        with col_v10:
            st.markdown(f"""
            <div class="metric-pill">
                <div class="metric-label">ICU Stay Elapsed</div>
                <div class="metric-val" style="color: #60A5FA;">{res['hour']} <span style="font-size:0.8rem; font-weight:500;">Hours</span></div>
                <div class="metric-norm">Sequential Observation</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)

        # ---------------------------------------------------------------------
        # TWO-COLUMN GRID: RISK TRAJECTORY & CUSTOM SCREENSHOT SHAP CARDS
        # ---------------------------------------------------------------------
        col_left, col_right = st.columns([1.05, 1])

        with col_left:
            st.markdown("<div class='card-heading'>📈 Hourly Sepsis Risk Trajectory Curve</div>", unsafe_allow_html=True)
            st.markdown("<div class='card-caption'>Evolution of deterioration risk leading up to the current observation hour.</div>", unsafe_allow_html=True)
            
            if res["all_hours"] is not None:
                fig_t, ax_t = plt.subplots(figsize=(7, 4.3))
                ax_t.plot(res["all_hours"], [p * 100 for p in res["all_probs"]], color="#DC2626", lw=2.4, label="ClarICU Sepsis Risk (%)")
                ax_t.axhline(res["thresh"] * 100, color="#64748B", linestyle="--", lw=1.2, label=f"Alert Cutoff ({res['thresh']*100:.1f}%)")
                ax_t.axvline(res["hour"], color="#2563EB", linestyle=":", lw=1.8, label=f"Selected Hour ({res['hour']})")
                ax_t.scatter([res["hour"]], [res["prob"] * 100], color="#2563EB", s=75, zorder=5)
                ax_t.set_xlabel("ICU Stay (Hours)", fontsize=9, fontweight="bold")
                ax_t.set_ylabel("Risk Score (%)", fontsize=9, fontweight="bold")
                ax_t.set_ylim(-2, 102)
                ax_t.grid(True, alpha=0.25)
                ax_t.legend(loc="upper left", fontsize=8)
                plt.tight_layout()
                st.pyplot(fig_t)
            else:
                st.info("Single time-point evaluation: Sequential trajectory history is available when inspecting historical patient stays.")

        with col_right:
            # Custom Screenshot-Accurate SHAP Attribution Cards
            top_pos = res["shap"]["top_drivers_positive"]
            top_neg = res["shap"]["top_drivers_negative"]
            shap_html = render_screenshot_shap_cards(top_pos, top_neg)
            st.html(shap_html)

        # ---------------------------------------------------------------------
        # GROUNDED CLINICAL NARRATIVE & GUIDELINE CITATIONS
        # ---------------------------------------------------------------------
        st.markdown("---")
        st.markdown("<div class='card-heading'>📄 Grounded Clinical Narrative & Guideline Citations</div>", unsafe_allow_html=True)
        st.markdown("<div class='card-caption'>Automated plain-language clinical translation strictly grounded in the XGBoost risk score, SHAP attributions, and consensus guidelines.</div>", unsafe_allow_html=True)
        
        # Narrative Box
        st.markdown(res["narrative"])
        
        # Guideline Evidence Cards
        st.markdown("##### 📚 Matching Clinical Consensus Guidelines (RAG Evidence):")
        for g in res["guidelines"]:
            st.info(f"**[{g['guideline']}] {g['title']}**\n\n> {g['text']}\n\n*Official Source: {g['source']}*")

# =============================================================================
# TAB 2: CLINICAL AI ASSISTANT & AGENT CONSOLE
# =============================================================================
with tab_agent:
    st.markdown("""
    <div class="card-heading">Clinical AI Conversational Agent</div>
    <div class="card-caption">Ask questions about the active patient's vitals, model reasoning, risk drivers, or clinical consensus guidelines. Powered by Groq LLM clinical reasoning.</div>
    """, unsafe_allow_html=True)

    st.markdown("##### Quick Clinical Queries:")
    qp1, qp2, qp3, qp4 = st.columns(4)
    with qp1:
        if st.button("❓ Why is risk score elevated?"):
            st.session_state.chat_history.append({"role": "user", "content": "Why is the risk score elevated for this patient?"})
    with qp2:
        if st.button("🧪 What do guidelines say about lactate?"):
            st.session_state.chat_history.append({"role": "user", "content": "What do guidelines say about this lactate level?"})
    with qp3:
        if st.button("📋 What are the model's limitations?"):
            st.session_state.chat_history.append({"role": "user", "content": "What are the limitations of this early warning model?"})
    with qp4:
        if st.button("🚨 What is the alert threshold cutoff?"):
            st.session_state.chat_history.append({"role": "user", "content": "What is the decision threshold and how was it selected?"})

    st.markdown("---")
    chat_container = st.container()

    active_res = st.session_state.last_analysis
    ctx = {
        "patient_id": active_res["pid"] if active_res else 177,
        "hour": active_res["hour"] if active_res else 87,
        "risk_score": active_res["prob"] if active_res else 0.504,
        "threshold": active_res["thresh"] if active_res else 0.0873,
        "top_drivers_pos": active_res["shap"]["top_drivers_positive"] if active_res else []
    }

    with chat_container:
        for msg in st.session_state.chat_history:
            if msg["role"] == "user":
                st.chat_message("user").markdown(msg["content"])
            else:
                st.chat_message("assistant").markdown(msg["content"])

        if st.session_state.chat_history and st.session_state.chat_history[-1]["role"] == "user":
            user_msg = st.session_state.chat_history[-1]["content"]
            with st.spinner("Agent analyzing patient context & guideline knowledge base..."):
                reply = narrative_engine.answer_question(user_msg, ctx)
                st.session_state.chat_history.append({"role": "assistant", "content": reply})
                st.rerun()

    user_input = st.chat_input("Ask the Clinical Assistant anything about this patient...")
    if user_input:
        st.session_state.chat_history.append({"role": "user", "content": user_input})
        st.rerun()

# =============================================================================
# TAB 3: MODEL BENCHMARK SUITE & PAPER METRICS (CLEAN, NO CODE DUMP)
# =============================================================================
with tab_benchmarks:
    st.markdown("""
    <div class="card-heading">Multi-Model Comparative Benchmarks (Trained from Scratch)</div>
    <div class="card-caption">Side-by-side performance comparison on the held-out PhysioNet 2019 test cohort across linear, gradient-boosted, and deep sequential paradigms.</div>
    """, unsafe_allow_html=True)

    # Multi-Model Comparison Table (Clean, High-Contrast, No washed-out highlights)
    comp_file = os.path.join(RESULTS_DIR, "model_comparison.csv")
    if os.path.exists(comp_file):
        df_raw = pd.read_csv(comp_file)
        display_cols = ["Model", "AUROC", "AUPRC", "Threshold", "Precision", "Recall", "F1-Score", "Specificity", "Brier Score"]
        cols_to_use = [c for c in display_cols if c in df_raw.columns]
        df_display = df_raw[cols_to_use].copy()
        
        # Annotate models
        df_display["Model"] = df_display["Model"].replace({
            "XGBoost": "XGBoost 🏆 (Champion Model)",
            "LSTM": "PyTorch LSTM",
            "Temporal Fusion Transformer": "PyTorch Temporal Fusion Transformer (TFT)",
            "Logistic Regression": "Logistic Regression (L2 Baseline)"
        })
        
        # Format metrics to 4 decimal places
        for c in ["AUROC", "AUPRC", "Threshold", "Precision", "Recall", "F1-Score", "Specificity", "Brier Score"]:
            if c in df_display.columns:
                df_display[c] = df_display[c].map(lambda x: f"{x:.4f}" if pd.notna(x) else "N/A")
                
        # Clean high-contrast table
        st.dataframe(df_display, use_container_width=True, hide_index=True)

    # Key Performance Summary KPI Cards
    st.markdown("##### 🏆 Champion Architecture Validation (Weighted XGBoost):")
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.metric("Test AUROC", "0.8203", "Highest Discrimination")
    with k2:
        st.metric("Specificity @ Cutoff", "86.5%", "Minimizes Alarm Fatigue")
    with k3:
        st.metric("Brier Calibration", "0.0345", "Lowest Probability Error")
    with k4:
        st.metric("Lead-Time Warning", "~6 Hours", "Prior to Sepsis-3 Onset")

    st.markdown("---")
    st.markdown("### Publication Figures (Ready for Paper / Report)")
    b1, b2 = st.columns(2)
    with b1:
        roc_f = os.path.join(FIG_DIR, "roc_curves.png")
        if os.path.exists(roc_f):
            st.image(roc_f, caption="Figure 1: Receiver Operating Characteristic (ROC) Multi-Model Comparison", use_container_width=True)
    with b2:
        prc_f = os.path.join(FIG_DIR, "pr_curves.png")
        if os.path.exists(prc_f):
            st.image(prc_f, caption="Figure 2: Precision-Recall (P-R) Curves with Baseline Prevalence", use_container_width=True)

    b3, b4 = st.columns(2)
    with b3:
        calib_f = os.path.join(FIG_DIR, "calibration_curves.png")
        if os.path.exists(calib_f):
            st.image(calib_f, caption="Figure 3: Probability Calibration Reliability Diagram", use_container_width=True)
    with b4:
        feat_f = os.path.join(FIG_DIR, "feature_importance.png")
        if os.path.exists(feat_f):
            st.image(feat_f, caption="Figure 4: Top 15 Physiological Features Driving Prediction (XGBoost)", use_container_width=True)

# =============================================================================
# TAB 4: CLINICAL GUIDELINES & GOVERNANCE (RAG)
# =============================================================================
with tab_guidelines:
    st.markdown("""
    <div class="card-heading">Curated Clinical Knowledge Base (RAG Corpus)</div>
    <div class="card-caption">Official consensus guideline definitions indexed in FAISS vector store used to ground GenAI explanations.</div>
    """, unsafe_allow_html=True)

    from claricu.rag.knowledge_base import GUIDELINE_CHUNKS
    for idx, c in enumerate(GUIDELINE_CHUNKS):
        with st.expander(f"📖 [{c['guideline']}] {c['title']}", expanded=(idx < 2)):
            st.markdown(f"**Official Source:** `{c['source']}`")
            st.markdown(f"> {c['text']}")
            st.markdown(f"**Indexed Clinical Keywords:** {', '.join([f'`{t}`' for t in c['tags']])}")
