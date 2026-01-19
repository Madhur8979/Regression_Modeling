from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer

# Define numeric columns
num_cols = [
    'int_rate','emp_length','annual_inc_log','loan_amnt_log','installment_log',
    'revol_bal_log','revol_util_log','dti_final','installment_to_income_ratio',
    'loan_amount_to_annual_income_ratio','credit_history_length_months','sub_grade_encoded',
    'delinq_2yrs','inq_last_6mths','open_acc','pub_rec','total_acc','tot_coll_amt',
    'tot_cur_bal','total_rev_hi_lim','subgrade_dti_interaction'
]

def get_preprocessor(X):
    # Add loan_purpose_* interactions to numeric
    num_with_interactions = num_cols + [c for c in X.columns if c.startswith('loan_purpose_')]
    cat_cols = [c for c in X.columns if c not in num_with_interactions]

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), num_with_interactions),
            ('passthrough', 'passthrough', cat_cols)
        ],
        remainder='drop'
    )
    return preprocessor, num_with_interactions, cat_cols