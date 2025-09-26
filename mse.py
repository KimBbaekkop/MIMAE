import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler

npts = '13'
mr = 1
original = pd.read_csv(f"/data/data3/csvs/{npts}.csv")
masked   = pd.read_csv(f"/data/data3/csvs/{npts}-0.{mr}.csv")
imputed  = pd.read_csv(f"/data/data3/imputed_files/{npts}-{mr}.csv")

target_cols = [
    'CDRSB', 'ADAS11', 'ADAS13', 'ADASQ4',
    'MMSE', 'RAVLT_immediate', 'RAVLT_learning', 'RAVLT_forgetting',
    'RAVLT_perc_forgetting', 
    # 'LDELTOTAL', 
    # 'DIGITSCOR',
    'TRABSCOR', 'FAQ', 
    # 'MOCA', 
    'mPACCdigit', 'mPACCtrailsB'
]

drop_unnamed = lambda df: df.loc[:, ~df.columns.str.contains(r'^Unnamed')]
original = drop_unnamed(original)
masked   = drop_unnamed(masked)
imputed  = drop_unnamed(imputed)

original_num = original[target_cols].copy()
masked_num   = masked[target_cols].copy()
imputed_num  = imputed[target_cols].copy()

original = original.reset_index(drop=True)
masked   = masked.reset_index(drop=True)
imputed  = imputed.reset_index(drop=True)

scaler = MinMaxScaler()
scaler.fit(original_num)

original_scaled = pd.DataFrame(scaler.transform(original_num), 
                               columns=target_cols, index=original.index)
masked_scaled   = pd.DataFrame(scaler.transform(masked_num), 
                               columns=target_cols, index=masked.index)
imputed_scaled  = pd.DataFrame(scaler.transform(imputed_num), 
                               columns=target_cols, index=imputed.index)

mask = masked_num.isna().to_numpy()

true_vals = original_scaled.to_numpy()[mask]
imp_vals  = imputed_scaled.to_numpy()[mask]

valid = np.isfinite(true_vals) & np.isfinite(imp_vals)

mse = np.mean((true_vals[valid] - imp_vals[valid]) ** 2)
print("MSE:", mse)