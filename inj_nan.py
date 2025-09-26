import numpy as np
import pandas as pd
import re

def clean_numeric_column(col):
    def clean_value(x):
        if pd.isna(x):
            return np.nan
        if isinstance(x, str):
            for pattern in [r"<\s*(\d+)", r">\s*(\d+)", r"(\d+(\.\d+)?)"]:
                match = re.match(pattern, x)
                if match:
                    return float(match.group(1))
            return np.nan
        return x
    return col.apply(clean_value)

npts = '13'
missingness_ratio = 0.1

np.random.seed(509)
df = pd.read_csv(f'/data/data3/csvs/{npts}.csv')  

numeric_columns = [
            'CDRSB','ADAS11', 'ADAS13', 'ADASQ4',
            'MMSE', 'RAVLT_immediate', 'RAVLT_learning', 'RAVLT_forgetting',
            'RAVLT_perc_forgetting',
            # 'LDELTOTAL', 
            # 'DIGITSCOR', 
            'TRABSCOR','FAQ', 
            # 'MOCA',
            'mPACCdigit', 'mPACCtrailsB'
        ]

for col in numeric_columns:
    df[col] = clean_numeric_column(df[col])

df_target = df[numeric_columns].copy()
n_cols = len(numeric_columns)
df_nan = df_target.copy()

for idx, row in df_nan.iterrows():
    row = row.copy()
    existing_nan_count = row.isna().sum()
    total_nan_target = int(missingness_ratio * n_cols)
    additional_nans = max(total_nan_target - existing_nan_count, 0)

    if additional_nans > 0:
        candidate_indices = row[~row.isna()].index.tolist()
        nan_indices = np.random.choice(candidate_indices, size=additional_nans, replace=False)
        row[nan_indices] = np.nan
        df_nan.loc[idx] = row

for col in numeric_columns:
    df[col] = df_nan[col]
df.to_csv(f"/data/data3/csvs/{npts}-{missingness_ratio}.csv", index=True)