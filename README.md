# ClarICU: Explainable, GenAI-Augmented Early Warning System for ICU Deterioration

**Authors:** Ayush Upadhyay (`E23CSEU1146`) & Tanistha Keshri (`E23CSEU1165`)  
**Course:** CSET343: AI in Healthcare / 7th Semester AIML Final Project  
**Dataset:** PhysioNet/Computing in Cardiology Challenge 2019  

---

## 📌 Executive Summary
ClarICU is an explainable early warning system that forecasts sepsis deterioration from hourly ICU physiological measurements. 

### Core Architecture & Separation of Concerns
1. **Prediction Engine (ML/DL)**: Weighted XGBoost (champion model), PyTorch LSTM, PyTorch Temporal Fusion Transformer (TFT), and Logistic Regression evaluated on 92 engineered features. The quantitative risk score is generated solely by the validated ML model—the LLM never predicts or modifies the score.
2. **Explainability Engine (SHAP)**: Computes local Shapley feature attributions (TreeExplainer) identifying which specific vitals and lab trends drove the prediction up or down.
3. **Clinical Guideline RAG (FAISS + MiniLM)**: Retrieves matching clinical consensus criteria (**Sepsis-3, SOFA, qSOFA, NEWS2**).
4. **GenAI Narrative & Chat Assistant**: Translates model outputs and retrieved guidelines into grounded clinical explanations and powers a patient-scoped Q&A chat.
5. **Interactive Dashboard & API**: Streamlit interface with patient selector, hourly replay slider, vital trend charts, SHAP attribution graphs, narrative panel, and benchmark reports.

---

## 📊 Experimental Results (Evaluated from Scratch on PhysioNet Test Cohort)

| Model Architecture | AUROC | AUPRC | Operating Threshold | Precision | Recall | F1-Score | Specificity | Brier Score | Status |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---|
| **Weighted XGBoost** | **0.8203** | **0.1340** | **0.0873** | **0.0897** | **0.4821** | **0.1513** | **0.8650** | **0.0345** | **Champion Model (Serving Engine)** |
| **PyTorch LSTM** | 0.6687 | 0.0649 | 0.0005 | 0.0615 | 0.5000 | 0.1096 | 0.7896 | 0.0392 | Recurrent sequence benchmark |
| **Logistic Regression** | 0.6296 | 0.1540 | 0.1705 | 0.0312 | 0.5893 | 0.0594 | 0.4958 | 0.1250 | Linear diagnostic baseline |
| **Temporal Fusion Transformer** | 0.5987 | 0.0517 | 0.0014 | 0.0235 | 0.8214 | 0.0458 | 0.0596 | 0.0390 | Attention sequence benchmark |

*All results, confusion matrices, and figures are saved under `results/`.*

---

## 🚀 How to Run

### 1. Launch Interactive Dashboard (Streamlit)
From the project directory:
```bash
streamlit run dashboard/app.py
```
Or double-click `run_dashboard.bat`.

### 2. Launch FastAPI Production Backend
```bash
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```
Interactive API documentation will be available at: `http://127.0.0.1:8000/docs`.

### 3. Re-run Entire Benchmark Suite
```bash
python training/train_all.py
```

---

## 📁 Directory Structure
```text
claricu/
├── data/
│   ├── download_and_prep.py     # PhysioNet cohort ingestion & 92-feature builder
│   └── processed/               # Train, val, test splits & replay cohort
├── models/
│   ├── logistic_regression.py   # Linear baseline
│   ├── xgboost_model.py         # Champion weighted XGBoost
│   ├── lstm_model.py            # PyTorch LSTM
│   └── tft_model.py             # PyTorch Temporal Fusion Transformer
├── pipeline/
│   └── feature_engineering.py   # 92-feature temporal transformation
├── explainability/
│   └── shap_explainer.py        # SHAP TreeExplainer local attribution
├── rag/
│   ├── knowledge_base.py        # Sepsis-3, SOFA, NEWS2 guideline corpus
│   └── retriever.py             # FAISS vector store & semantic search
├── narrative/
│   └── generator.py             # GenAI grounded clinical narrative & chat
├── backend/
│   └── main.py                  # FastAPI REST endpoints
├── dashboard/
│   └── app.py                   # Streamlit clinical dashboard
├── artifacts/
│   ├── models/                  # Serialized weights (XGBoost, LSTM, TFT, LogReg)
│   ├── preprocessing/           # Fitted medians, feature scalers, 92 feature schema
│   └── rag/                     # FAISS index and metadata
└── results/
    ├── model_comparison.csv     # Complete metric comparison table
    ├── model_metrics.json       # Detailed JSON performance logs
    ├── confusion_matrices.json  # TP, FP, TN, FN counts
    ├── paper_table_latex.txt    # IEEE LaTeX table ready for paper
    └── figures/                 # ROC curves, PR curves, Calibration, Feature Importance
```
