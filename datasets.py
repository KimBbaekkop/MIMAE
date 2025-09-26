import torch
import torchio as tio
import os
from torchio import SubjectsDataset
from tqdm import tqdm
from sklearn.preprocessing import MinMaxScaler
import numpy as np
import joblib
import re
import pandas as pd


class ADDdataset_bio_nan(tio.SubjectsDataset):
    def __init__(self, data_df, transform=None, img_dir='/', disable=False,
                 scaler_save_path='scalers/numeric_scaler.pkl',
                 use_existing_scaler=False):
        scaler_save_path = os.path.join(scaler_save_path, "numeric_scaler.pkl")
        self.transform = transform
        self.img_dir = img_dir

        self.numeric_columns = [
            'CDRSB', 'ADAS11', 'ADAS13', 'ADASQ4',
            'MMSE', 'RAVLT_immediate', 'RAVLT_learning', 'RAVLT_forgetting',
            'RAVLT_perc_forgetting',
            'LDELTOTAL', 
            'DIGITSCOR', 
            'TRABSCOR','FAQ', 
            'MOCA',
            'mPACCdigit', 'mPACCtrailsB'
        ]

        data_df = data_df.dropna(subset=['DX2', 'New_Path']).reset_index(drop=True)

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

        for col in self.numeric_columns:
            data_df[col] = clean_numeric_column(data_df[col])

        self.label_encoders = {}

        if use_existing_scaler:
            scaler = joblib.load(scaler_save_path)
            print(f"[INFO] Loaded existing scaler from {scaler_save_path}")
        else:
            scaler = MinMaxScaler()
            scaler.fit(data_df[self.numeric_columns])
            os.makedirs(os.path.dirname(scaler_save_path), exist_ok=True)
            joblib.dump(scaler, scaler_save_path)
            print(f"[INFO] Saved new scaler to {scaler_save_path}")

        data_df[self.numeric_columns] = scaler.transform(data_df[self.numeric_columns])

        self.scaler = scaler
        self.data_df = data_df

        subjects = []
        for idx in tqdm(range(len(data_df)), desc="Loading dataset", disable=disable):
            row = data_df.iloc[idx]
            img_file = os.path.basename(row['New_Path'])
            tensor_name = img_file.split('.')[0] + '.pt'
            tensor_path = os.path.join(self.img_dir, tensor_name)

            try:
                img_tensor = torch.load(tensor_path, weights_only=True)
                img = tio.Image(tensor=img_tensor, type=tio.INTENSITY)
            except Exception as e:
                raise ValueError(f"Error loading image {tensor_path}: {e}")

            numeric_vals = row[self.numeric_columns].values.astype(np.float32)

            numeric_tensor = torch.tensor(numeric_vals)

            label_tensor = torch.tensor(row['DX2'], dtype=torch.long)

            subject = tio.Subject(
                image=img,
                data=numeric_tensor,
                label=label_tensor
            )
            subjects.append(subject)

        super().__init__(subjects)

    def __getitem__(self, idx):
        return super().__getitem__(idx)


class ADDdataset_bio(SubjectsDataset):
    def __init__(self, data_df, transform=None, img_dir='/', disable=False,
                 scaler_save_path='scalers/numeric_scaler.pkl',
                 use_existing_scaler=False):

        scaler_save_path = os.path.join(scaler_save_path, "numeric_scaler.pkl")

        self.transform = transform
        self.img_dir = img_dir

        self.numeric_columns = [
            'CDRSB',
            'ADAS11','ADAS13','ADASQ4',
            'MMSE','RAVLT_immediate','RAVLT_learning','RAVLT_forgetting',
            'RAVLT_perc_forgetting',
            'LDELTOTAL',
            'DIGITSCOR',
            'TRABSCOR',
            'FAQ',
            'MOCA',
            'mPACCdigit', 'mPACCtrailsB'
        ]

        def clean_numeric_column(col):
            def clean_value(x):
                if isinstance(x, str):
                    match = re.match(r"<\s*(\d+)", x)
                    if match:
                        return float(match.group(1))
                    match = re.match(r">\s*(\d+)", x)
                    if match:
                        return float(match.group(1))
                    match = re.match(r"(\d+(\.\d+)?)", x)
                    if match:
                        return float(match.group(1))
                return x
            return col.apply(clean_value)

        for col in self.numeric_columns:
            data_df[col] = clean_numeric_column(data_df[col])

        if use_existing_scaler:
            scaler = joblib.load(scaler_save_path)
            print(f"[INFO] Loaded existing scaler from {scaler_save_path}")
        else:
            scaler = MinMaxScaler()
            scaler.fit(data_df[self.numeric_columns])
            os.makedirs(os.path.dirname(scaler_save_path), exist_ok=True)
            joblib.dump(scaler, scaler_save_path)
            print(f"[INFO] Saved new scaler to {scaler_save_path}")
        data_df[self.numeric_columns] = scaler.transform(data_df[self.numeric_columns])
        self.scaler = scaler

        self.data_df = data_df

        subjects = []
        for idx in tqdm(range(len(data_df)), desc="Loading dataset", disable=disable):
            row = data_df.iloc[idx]
            img_file = os.path.basename(row['New_Path'])
            tensor_name = img_file.split('.')[0] + '.pt'
            tensor_path = os.path.join(self.img_dir, tensor_name)

            try:
                img_tensor = torch.load(tensor_path, weights_only=True)
                img = tio.Image(tensor=img_tensor, type=tio.INTENSITY)
            except Exception as e:
                raise ValueError(f"Error loading image {tensor_path}: {e}")

            numeric_tensor = torch.tensor(row[self.numeric_columns].values.astype(np.float32))
            label_tensor = torch.tensor(row['DX2'], dtype=torch.long)
            # label_tensor = torch.tensor(row['DX2'] - 1, dtype=torch.long)

            subject = tio.Subject(
                image=img,
                data=numeric_tensor,
                label=label_tensor
            )
            subjects.append(subject)

        super().__init__(subjects)

    def __getitem__(self, idx):
        subject = super().__getitem__(idx)
        return subject
    