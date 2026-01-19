import pandas as pd
import numpy as np  

def bucket_emp_length(x):
    if pd.isnull(x):
        return "Unknown"
    elif x <= 2:
        return "Low Stability"
    elif 3 <= x <= 5:
        return "Medium Stability"
    elif 6 <= x <= 10:
        return "High Stability"
    else:
        return "Unknown"

def bucket_income(x):
    if x < 10:   # log ~ income < ~22k
        return "Low Income"
    elif 10 <= x < 11:  # log ~ income ~22k–60k
        return "Medium Income"
    else:        # log ~ income > ~60k
        return "High Income"



def feture_engineering(df: pd.DataFrame) -> pd.DataFrame:
    """Perform feature engineering on the DataFrame."""
    
    # normalize annual_inc by log transformation and  capping outliers and flagging them
    if 'annual_inc' in df.columns:
        df['annual_inc_log'] = np.log1p(df['annual_inc'])
        upper_bound = df['annual_inc'].quantile(0.95)
        lower_bound = df['annual_inc'].quantile(0.05)
        df['annual_inc_capped'] = df['annual_inc'].clip(upper=upper_bound, )
        df['annual_inc_outlier_flag'] = np.where((df['annual_inc'] < lower_bound) | (df['annual_inc'] > upper_bound), 1, 0)

    # normalize loan_amnt by log transformation and capping outliers and flagging them
    if 'loan_amnt' in df.columns:
        df['loan_amnt_log'] = np.log1p(df['loan_amnt'])
        upper_bound_loan = df['loan_amnt'].quantile(0.95)
        lower_bound_loan = df['loan_amnt'].quantile(0.05)
        df['loan_amnt_capped'] = df['loan_amnt'].clip(upper=upper_bound_loan)
        df['loan_amnt_outlier_flag'] = np.where((df['loan_amnt'] < lower_bound_loan) | (df['loan_amnt'] > upper_bound_loan), 1, 0)
    
    # normalize revol_util by log transformation and capping outliers and flagging them
    if 'revol_util' in df.columns:
        df['revol_util_log'] = np.log1p(df['revol_util'])
        upper_bound_revol = df['revol_util'].quantile(0.95)
        lower_bound_revol = df['revol_util'].quantile(0.05)
        df['revol_util_capped'] = df['revol_util'].clip(upper=upper_bound_revol)
        df['revol_util_outlier_flag'] = np.where((df['revol_util'] < lower_bound_revol) | (df['revol_util'] > upper_bound_revol), 1, 0)

    # normalize installment by log transformation and capping outliers and flagging them
    if 'installment' in df.columns:
        df['installment_log'] = np.log1p(df['installment'])
        upper_bound_installment = df['installment'].quantile(0.95)
        lower_bound_installment = df['installment'].quantile(0.05)
        df['installment_capped'] = df['installment'].clip(upper=upper_bound_installment)
        df['installment_outlier_flag'] = np.where((df['installment'] < lower_bound_installment) | (df['installment'] > upper_bound_installment), 1, 0)

    # normalize revol_bal by log transformation and capping outliers and flagging them
    if 'revol_bal' in df.columns:   
        df['revol_bal_log'] = np.log1p(df['revol_bal'])
        upper_bound_revol_bal = df['revol_bal'].quantile(0.95)
        lower_bound_revol_bal = df['revol_bal'].quantile(0.05)
        df['revol_bal_capped'] = df['revol_bal'].clip(upper=upper_bound_revol_bal)
        df['revol_bal_outlier_flag'] = np.where((df['revol_bal'] < lower_bound_revol_bal) | (df['revol_bal'] > upper_bound_revol_bal), 1, 0)    

    #caping dti column and flagging outliers
    if 'dti' in df.columns: 
        upper_bound_dti = df['dti'].quantile(0.99)
        lower_bound_dti = df['dti'].quantile(0.01)
        df['dti_capped'] = df['dti'].clip(upper=upper_bound_dti)
        df['dti_outlier_flag'] = np.where((df['dti'] < lower_bound_dti) | (df['dti'] > upper_bound_dti), 1, 0)
    
    #caping revol_bal column and flagging outliers
    if 'revol_bal' in df.columns: 
        upper_bound_revol_bal = df['revol_bal'].quantile(0.99)
        lower_bound_revol_bal = df['revol_bal'].quantile(0.01)
        df['revol_bal_capped'] = df['revol_bal'].clip(upper=upper_bound_revol_bal)
        df['revol_bal_outlier_flag'] = np.where((df['revol_bal'] < lower_bound_revol_bal) | (df['revol_bal'] > upper_bound_revol_bal), 1, 0)

    # convert subgrade to - Ordinal encode
    print("Working on subgrade encoding")
    if 'sub_grade' in df.columns:
        subgrade_mapping = {grade: i+1 for i, grade in enumerate(sorted(df['sub_grade'].dropna().unique()))}
        df['sub_grade_encoded'] = df['sub_grade'].map(subgrade_mapping)
    
    # conver grade to ordinal encode
    if 'grade' in df.columns:
        grade_mapping = {grade: i+1 for i, grade in enumerate(sorted(df['grade'].dropna().unique()))}
        df['grade_encoded'] = df['grade'].map(grade_mapping)

    # 'home_ownership','purpose','verification_status','application_type' doing one hot encoding
    df = pd.get_dummies(df, columns=['home_ownership','purpose','verification_status','application_type'], drop_first=True, dtype=int)

    # merge dti and dti_joint into a single feature
    if 'dti' in df.columns and 'dti_joint' in df.columns:
        df['dti_final'] = df['dti_joint'].fillna(df['dti'])

    #installment to income ratio
    if 'installment' in df.columns and 'annual_inc' in df.columns:
        df['installment_to_income_ratio'] = df['installment'] / (df['annual_inc'] / 12)
        df['installment_to_income_ratio'].replace([np.inf, -np.inf], 1, inplace=True)

    # loan amount to annual income ratio    
    if 'loan_amnt' in df.columns and 'annual_inc' in df.columns:
        df['loan_amount_to_annual_income_ratio'] = df['loan_amnt'] / df['annual_inc']
        df['loan_amount_to_annual_income_ratio'].replace([np.inf, -np.inf], 1, inplace=True)


    # creadit history length in months
    if 'earliest_cr_line' in df.columns and 'issue_d' in df.columns:
        df['credit_history_length_months'] = ((df['issue_d'] - df['earliest_cr_line']).dt.days) / 30.44
        df['credit_history_length_months'] = df['credit_history_length_months'].apply(lambda x: x if x >= 0 else np.nan)
    # impute credit_history_length_months with median if missing
        df['credit_history_length_months'] = df['credit_history_length_months'].replace([np.nan], 0)

    # bucket emp_length into categories
    if 'emp_length' in df.columns:  
        df['emp_stability_bucket'] = df['emp_length'].apply(bucket_emp_length)

    # bucket emp_length into categories - one hot encoding
        df = pd.get_dummies(df, columns=['emp_stability_bucket'], drop_first=True, dtype=int)

    df['mths_since_last_major_derog'] = df['mths_since_last_major_derog'].fillna(-1)
    df['derog_missing_flag'] = (df['mths_since_last_major_derog'] == -1).astype(int)

    df['mths_since_last_delinq'] = df['mths_since_last_delinq'].fillna(-1)
    df['delinq_missing_flag'] = (df['mths_since_last_delinq'] == -1).astype(int)


    # bucket annual_inc_log into categories
    if 'annual_inc_log' in df.columns:
        df['income_bucket'] = df['annual_inc_log'].apply(bucket_income)

    # one hot encoding for income_bucket
        df = pd.get_dummies(df,columns=['income_bucket'], drop_first=True, dtype=int)


    # create target variable 'default_flag' from  'loan_status'
    df['default_flag'] = df['loan_status'].apply(lambda x: 1 if x == 'Charged Off' else 0)

    # Loop through all purpose dummy columns
    purpose_cols = [col for col in df.columns if col.startswith('purpose_')]
    for col in purpose_cols:
        df[f'loan_{col}_interaction'] = df['loan_amnt_log'] * df[col]

    # interaction between subgrade_encoded and dti_final
    df['subgrade_dti_interaction'] = df['sub_grade_encoded'] * df['dti_final']

    # remove leackage columns
    leakage_columns = ['total_pymnt', 'total_pymnt_inv', 'total_rec_prncp', 'total_rec_int',
                       'total_rec_late_fee', 'recoveries', 'collection_recovery_fee', 'last_pymnt_amnt',
                       'Row ID', 'id', 'member_id', 'out_prncp', 'last_pymnt_d', 'next_pymnt_d', 'last_credit_pull_d',
                       'annual_inc_joint', 'dti_joint', 'emp_title', 'title', 'grade', 'sub_grade',
                       'annual_inc_outlier_flag', 'loan_amnt_outlier_flag',
                       'revol_util_outlier_flag', 'installment_outlier_flag',
                       'revol_bal_outlier_flag', 'dti_outlier_flag',
                       'annual_inc_capped', 'loan_amnt_capped', 'revol_util_capped',
                       'installment_capped', 'revol_bal_capped', 'dti_capped',
                       'initial_list_status','issue_d','earliest_cr_line','loan_status'

                       ]
    df.drop(columns=[col for col in leakage_columns if col in df.columns], inplace=True)



    return df