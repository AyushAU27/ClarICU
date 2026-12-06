"""
ClarICU: SHAP Local Explainability Engine
Computes exact Shapley feature attributions using TreeExplainer on XGBoost predictions.
"""
import os
import sys
import json
import joblib
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np
import pandas as pd
import shap

CLINICAL_UNITS = {
    "heart_rate": "bpm",
    "spo2": "%",
    "temp": "°C",
    "sbp": "mmHg",
    "map_bp": "mmHg",
    "dbp": "mmHg",
    "resp_rate": "breaths/min",
    "wbc": "x10³/µL",
    "lactate": "mmol/L",
    "creatinine": "mg/dL",
    "icu_hour": "hours"
}

NORMAL_RANGES = {
    "heart_rate": "60–100 bpm",
    "spo2": "95–100%",
    "temp": "36.5–37.5 °C",
    "sbp": "90–120 mmHg",
    "map_bp": "70–100 mmHg",
    "dbp": "60–80 mmHg",
    "resp_rate": "12–20 breaths/min",
    "wbc": "4.0–11.0 x10³/µL",
    "lactate": "0.5–2.0 mmol/L",
    "creatinine": "0.6–1.2 mg/dL"
}

class SepsisShapExplainer:
    def __init__(self, model, feature_columns, scaler=None):
        self.model = model
        self.feature_columns = feature_columns
        self.scaler = scaler
        self.explainer = shap.TreeExplainer(self.model)

    def explain_instance(self, x_scaled, x_raw_series=None, top_k=5):
        """
        Explains an individual patient-hour prediction.
        x_scaled: 1D or 2D array of standardized features matching feature_columns.
        x_raw_series: Optional pandas Series with unscaled clinical values.
        """
        if isinstance(x_scaled, pd.DataFrame):
            x_arr = x_scaled.to_numpy()
        elif isinstance(x_scaled, pd.Series):
            x_arr = x_scaled.to_numpy().reshape(1, -1)
        elif len(x_scaled.shape) == 1:
            x_arr = x_scaled.reshape(1, -1)
        else:
            x_arr = x_scaled
            
        shap_vals = self.explainer.shap_values(x_arr)
        if isinstance(shap_vals, list):
            # Binary classification format [class_0, class_1]
            s_vals = shap_vals[1][0]
        elif len(shap_vals.shape) == 2:
            s_vals = shap_vals[0]
        else:
            s_vals = shap_vals
            
        # Rank features
        feature_contributions = []
        for feat_name, s_val in zip(self.feature_columns, s_vals):
            raw_val = None
            if x_raw_series is not None and feat_name in x_raw_series:
                raw_val = x_raw_series[feat_name]
                
            unit = CLINICAL_UNITS.get(feat_name, "")
            norm_range = NORMAL_RANGES.get(feat_name, "Clinical norm")
            
            # Identify readable category
            category = "vital_sign" if any(v in feat_name for v in ["heart_rate", "spo2", "temp", "sbp", "map", "dbp", "resp"]) else "laboratory"
            if "rate_1h" in feat_name or "trend" in feat_name:
                category = "dynamic_trend"
            elif "missing" in feat_name or "invalid" in feat_name:
                category = "measurement_pattern"
                
            feature_contributions.append({
                "feature": feat_name,
                "shap_value": float(s_val),
                "abs_shap": abs(float(s_val)),
                "raw_value": float(raw_val) if raw_val is not None and np.isfinite(raw_val) else None,
                "unit": unit,
                "normal_range": norm_range,
                "category": category,
                "impact": "Increases Risk" if s_val > 0 else "Protective / Lowers Risk"
            })
            
        # Sort by absolute SHAP impact
        feature_contributions.sort(key=lambda x: x["abs_shap"], reverse=True)
        
        top_positive = [f for f in feature_contributions if f["shap_value"] > 0][:top_k]
        top_negative = [f for f in feature_contributions if f["shap_value"] < 0][:top_k]
        
        return {
            "all_features": feature_contributions,
            "top_drivers_positive": top_positive,
            "top_drivers_negative": top_negative,
            "base_value": float(self.explainer.expected_value) if hasattr(self.explainer, "expected_value") else 0.0
        }
