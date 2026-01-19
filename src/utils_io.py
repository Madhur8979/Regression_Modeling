import pandas as pd

from .config import DATA_PROCESSED

def load_modeling_data():
    return pd.read_excel(DATA_PROCESSED)
def save_excel(df, path):
    df.to_excel(path, index=False)

