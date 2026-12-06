"""
ClarICU: XGBoost Classifier Model
"""
import xgboost as xgb
import joblib

def create_xgboost_model(scale_pos_weight=1.0, max_depth=5, learning_rate=0.05, n_estimators=300, random_state=42):
    return xgb.XGBClassifier(
        objective="binary:logistic",
        eval_metric="aucpr",
        scale_pos_weight=scale_pos_weight,
        max_depth=max_depth,
        learning_rate=learning_rate,
        n_estimators=n_estimators,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=10,
        tree_method="hist",
        random_state=random_state,
        n_jobs=-1
    )

def save_model(model, path):
    joblib.dump(model, path)

def load_model(path):
    return joblib.load(path)
