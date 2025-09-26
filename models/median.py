import pandas as pd
import os

numeric_columns = [
    'CDRSB', 'ADAS11', 'ADAS13', 'ADASQ4',
    'MMSE', 'RAVLT_immediate', 'RAVLT_learning', 'RAVLT_forgetting',
    'RAVLT_perc_forgetting', 
    'LDELTOTAL', 
    'DIGITSCOR',
    'TRABSCOR', 'FAQ', 
    'MOCA', 
    'mPACCdigit', 'mPACCtrailsB'
]

npts = '16'
df = pd.read_csv('/data/data3/total_matched_adni_instances.csv').reset_index(drop=True)

df[numeric_columns] = df[numeric_columns].apply(
    lambda col: col.fillna(col.median())
)

save_path = os.path.join('/data/data3/imputed_files', f'{npts}-median.csv')

df.to_csv(save_path, index=False)