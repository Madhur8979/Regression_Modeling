# Regression Modeling Project

## 📌 Overview
This project demonstrates a **regression modeling workflow** for loan portfolio data.  
It covers data preprocessing, feature engineering, model training, evaluation, and reporting.  
The goal is to showcase a clean, reproducible pipeline for predictive modeling.

---

## 🗂 Project Structure

Regression_Modeling/
├─ data/
│  ├─ raw/                        # original datasets (excluded via .gitignore)
│  │   ├─ Case_Data.csv
│  │   ├─ new_file.xlsx
│  │   ├─ new_file1.xlsx
│  │   └─ synthetic_loan_data_balanced.xlsx
│  └─ processed/                  # cleaned datasets (excluded via .gitignore)
│      ├─ final_loan_dataset.csv
│      ├─ loan_data_processed.xlsx
│      ├─ loan_data_processed1.xlsx
│      ├─ loan_predictions.csv
│      └─ loan_predictions_extract.csv
├─ models/                        # saved model artifacts
│  ├─ logreg.pkl
│  ├─ rf.pkl
│  └─ xgb.pkl
├─ notebooks/                     # Jupyter notebooks
│  ├─ eda.ipynb
│  ├─ eda_with_processed_data.ipynb
│  ├─ eda_for_dash_after_model.ipynb
│  ├─ baseline_log_reg.ipynb
│  ├─ tree_model.ipynb
│  └─ generate_data.ipynb
├─ reports/                       # evaluation outputs
│  ├─ feature_importance.csv
│  ├─ model_metrics.json
│  ├─ model_metrics_rf.json
│  ├─ model_metrics_xgb.json
│  └─ figures/
├─ src/                           # source code
│  ├─ config.py
│  ├─ data_cleaning.py
│  ├─ feture_engg.py              # (typo, should be feature_engg.py)
│  ├─ preprocess.py
│  ├─ metrics.py
│  ├─ train_logreg.py
│  ├─ test_baseline.py
│  ├─ test_tree_model.py
│  ├─ utils_io.py
│  ├─ __init__.py
│  └─ __inti__.py                 # (duplicate/typo, consider removing)
├─ requirements.txt               # Python dependencies
├─ README.md                      # documentation
└─ .gitignore                     # ignore rules (data, cache, large files)

---

## 🚀 How to Run
1. Clone the repository:
   ```bash
   git clone https://github.com/Madhur8979/Regression_Modeling.git
   cd Regression_Modeling

2. Install dependencies:
   pip install -r requirements.txt
3. - Run preprocessing:
    baseline_log_reg.ipynb
    tree_model.ipynb
    
