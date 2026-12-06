"""
ClarICU: Logistic Regression Diagnostic Baseline
"""
from sklearn.linear_model import LogisticRegression
import joblib

def create_logistic_regression(C=1.0, max_iter=1000, random_state=42):
    return LogisticRegression(
        C=C,
        max_iter=max_iter,
        random_state=random_state,
        class_weight="balanced",
        solver="lbfgs"
    )

def save_model(model, path):
    joblib.dump(model, path)

def load_model(path):
    return joblib.load(path)
