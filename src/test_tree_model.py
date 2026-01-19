import joblib
import pandas as pd
import numpy as np
from pathlib import Path

# -------------------------------
# 1. Load models
# -------------------------------
rf_pipe = joblib.load(Path("models/rf.pkl"))
xgb_pipe = joblib.load(Path("models/xgb.pkl"))

# -------------------------------
# 2. Define schema (69 columns)
# -------------------------------
feature_cols = [
    'loan_amnt', 'funded_amnt', 'term', 'int_rate', 'installment',
    'emp_length', 'annual_inc', 'dti', 'delinq_2yrs', 'inq_last_6mths',
    'mths_since_last_delinq', 'open_acc', 'pub_rec', 'revol_bal',
    'revol_util', 'total_acc', 'collections_12_mths_ex_med',
    'mths_since_last_major_derog', 'acc_now_delinq', 'tot_coll_amt',
    'tot_cur_bal', 'total_rev_hi_lim', 'annual_inc_log', 'loan_amnt_log',
    'revol_util_log', 'installment_log', 'revol_bal_log',
    'sub_grade_encoded', 'grade_encoded', 'home_ownership_MORTGAGE',
    'home_ownership_OWN', 'home_ownership_RENT', 'purpose_credit_card',
    'purpose_debt_consolidation', 'purpose_home_improvement',
    'purpose_house', 'purpose_major_purchase', 'purpose_medical',
    'purpose_moving', 'purpose_other', 'purpose_renewable_energy',
    'purpose_small_business', 'purpose_vacation',
    'verification_status_Source Verified', 'verification_status_Verified',
    'application_type_JOINT', 'dti_final', 'installment_to_income_ratio',
    'loan_amount_to_annual_income_ratio', 'credit_history_length_months',
    'emp_stability_bucket_Low Stability',
    'emp_stability_bucket_Medium Stability', 'derog_missing_flag',
    'delinq_missing_flag', 'income_bucket_Low Income',
    'income_bucket_Medium Income', 'default_flag',
    'loan_purpose_credit_card_interaction',
    'loan_purpose_debt_consolidation_interaction',
    'loan_purpose_home_improvement_interaction',
    'loan_purpose_house_interaction',
    'loan_purpose_major_purchase_interaction',
    'loan_purpose_medical_interaction', 'loan_purpose_moving_interaction',
    'loan_purpose_other_interaction',
    'loan_purpose_renewable_energy_interaction',
    'loan_purpose_small_business_interaction',
    'loan_purpose_vacation_interaction', 'subgrade_dti_interaction'
]

# -------------------------------
# 3. Helper function to build entry
# -------------------------------
def make_entry(loan_amnt, annual_inc, int_rate, dti, sub_grade, purpose="debt_consolidation"):
    entry = {col: 0 for col in feature_cols}

    # Raw values
    entry['loan_amnt'] = loan_amnt
    entry['funded_amnt'] = loan_amnt
    entry['term'] = 36
    entry['int_rate'] = int_rate
    entry['installment'] = loan_amnt / 36
    entry['emp_length'] = 5
    entry['annual_inc'] = annual_inc
    entry['dti'] = dti
    entry['delinq_2yrs'] = 0
    entry['inq_last_6mths'] = 1
    entry['open_acc'] = 10
    entry['pub_rec'] = 0
    entry['revol_bal'] = 5000
    entry['revol_util'] = 45.0
    entry['total_acc'] = 25
    entry['tot_cur_bal'] = 15000
    entry['total_rev_hi_lim'] = 20000

    # Engineered/log features
    entry['annual_inc_log'] = np.log(annual_inc)
    entry['loan_amnt_log'] = np.log(loan_amnt)
    entry['installment_log'] = np.log(entry['installment'])
    entry['revol_bal_log'] = np.log(entry['revol_bal'])
    entry['revol_util_log'] = np.log(max(entry['revol_util'], 1))

    entry['sub_grade_encoded'] = sub_grade
    entry['grade_encoded'] = sub_grade // 5

    # Dummy flags
    entry['home_ownership_RENT'] = 1
    if purpose == "debt_consolidation":
        entry['purpose_debt_consolidation'] = 1
    elif purpose == "credit_card":
        entry['purpose_credit_card'] = 1
    else:
        entry['purpose_other'] = 1

    entry['verification_status_Verified'] = 1
    entry['dti_final'] = dti
    entry['installment_to_income_ratio'] = entry['installment'] / annual_inc
    entry['loan_amount_to_annual_income_ratio'] = loan_amnt / annual_inc
    entry['credit_history_length_months'] = 120
    entry['income_bucket_Medium Income'] = 1
    entry['subgrade_dti_interaction'] = sub_grade * dti

    return pd.DataFrame([entry])

# -------------------------------
# 4. Define scenarios (tuple style)
# -------------------------------
scenarios = [
    ("Low risk", make_entry(loan_amnt=5000, annual_inc=120000, int_rate=7.5, dti=10, sub_grade=5, purpose="credit_card")),
    ("Medium risk", make_entry(loan_amnt=15000, annual_inc=60000, int_rate=12.5, dti=18, sub_grade=15, purpose="debt_consolidation")),
    ("High risk", make_entry(loan_amnt=25000, annual_inc=30000, int_rate=20.0, dti=30, sub_grade=25, purpose="small_business")),
]

# -------------------------------
# 5. Run predictions
# -------------------------------
threshold = 0.5

for label, df in scenarios:
    rf_prob = rf_pipe.predict_proba(df)[:, 1][0]
    rf_pred = int(rf_prob >= threshold)

    xgb_prob = xgb_pipe.predict_proba(df)[:, 1][0]
    xgb_pred = int(xgb_prob >= threshold)

    print(f"\n{label}")
    print(f"  Random Forest → Probability: {rf_prob:.3f}, Predicted class: {rf_pred}")
    print(f"  XGBoost       → Probability: {xgb_prob:.3f}, Predicted class: {xgb_pred}")