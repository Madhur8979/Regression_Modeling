import pandas as pd
import numpy as np

percentage_columns = ["int_rate", "revol_util"]
date_columns = ["issue_d", "last_pymnt_d", "next_pymnt_d", "earliest_cr_line", "last_credit_pull_d"]

def percentage_to_numeric(df: pd.DataFrame) -> pd.DataFrame:
    """Convert percentage string columns to numeric."""
    for col in percentage_columns:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col].astype(str).str.strip().replace({"%": "", "": np.nan, "nan": np.nan, "None": np.nan}))
    return df

def clean_dates(df: pd.DataFrame) -> pd.DataFrame:
    """Convert date string columns to datetime."""
    for col in date_columns:
        if col in df.columns:
            if  pd.api.types.is_datetime64_any_dtype(df[col]): 
                df[col] = pd.to_datetime(df[col], errors='coerce')
    return df
def parse_emp_length(series : pd.Series) -> pd.Series:
    

    if series is None:
        return series
    s= series.astype(str).str.strip().replace({"":np.nan,"nan":np.nan,"None":np.nan})
    s = s.str.replace(r'[^0-9.]', '', regex=True).astype(float)
    s= pd.to_numeric(s, errors="coerce")
    return s

def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Apply all cleaning functions to the DataFrame."""
    # reomve rows with missing values less then 5% of the data left date
    df.dropna(subset=['emp_length','revol_util','last_credit_pull_d','emp_title'], inplace=True)
    df.drop('Unnamed: 50', axis=1, inplace=True, errors='ignore')
    df = percentage_to_numeric(df)
    df = clean_dates(df)
    if 'emp_length' in df.columns:
        df['emp_length'] = df['emp_length'].astype(str)
        df.loc[df['emp_length'].str.contains('<', na=False),'emp_length']=0.5
        df['emp_length'] = parse_emp_length(df['emp_length'])
    # imputing emp_title based on purpose
    df['title'] = df.groupby('purpose')['title'].transform('first')
    # clean term column
    if pd.api.types.is_object_dtype(df['term']):
        df['term'] = df['term'].astype(str).str.extract(r'(\d+)').astype(int)


    return df

    

