import torch
import torchio as tio
import os
from torch.utils.data import Dataset
from torchio import SubjectsDataset
from tqdm import tqdm
from sklearn.model_selection import train_test_split
class ADDdataset(SubjectsDataset):  # 🔹 SubjectsDataset을 상속받아야 TorchIO가 인식할 수 있음
    def __init__(self, data_df, transform=None, img_dir='/', disable = False):
        self.data_df = data_df
        self.transform = transform
        self.img_dir = img_dir
        subjects = []

        # 🔥 tqdm 추가하여 로딩 진행률 표시
        for idx in tqdm(range(len(data_df)), desc="Loading dataset", unit="sample", disable= disable):
            img_path = data_df.iloc[idx]['New_Path']
            img_path = os.path.join(self.img_dir, img_path.split('/')[-1])
            target = data_df.iloc[idx]['DX2']
            target = torch.tensor(target, dtype=torch.long)
            
            # 🔹 .pt 파일 로드
            try:
                tensorname = img_path.split('/')[-1]
                tensorname = tensorname.split('.')[0] + '.pt'
                tensor_path = os.path.join(self.img_dir, tensorname)
                img_tensor = torch.load(tensor_path)  # (C, H, W, D) 형식인지 확인 필요
                img = tio.Image(tensor=img_tensor, type=tio.INTENSITY)  # 🔹 (1, D, H, W) 형식으로 변환
            except Exception as e:
                raise ValueError(f"Error loading image {tensor_path}: {e}")

            # 🔹 TorchIO Subject 생성
            subject = tio.Subject(image=img, label=target)
            subjects.append(subject)

        # 🔹 TorchIO의 SubjectsDataset 초기화
        super().__init__(subjects)
        
    def __getitem__(self, idx):
        subject = super().__getitem__(idx)
        # if self.transform:
        #     subject = self.transform(subject)  # 🔥 transform을 개별적으로 적용
        
        return subject

class ADDdataset_subj(tio.SubjectsDataset):  # 🔹 SubjectsDataset을 상속받아야 TorchIO가 인식할 수 있음
    def __init__(self, data_df, transform=None, img_dir='/', disable=False):
        self.data_df = data_df
        self.transform = transform
        self.img_dir = img_dir
        subjects = []

        # 🔥 tqdm 추가하여 로딩 진행률 표시
        for idx in tqdm(range(len(data_df)), desc="Loading dataset", unit="sample", disable=disable):
            img_path = data_df.iloc[idx]['New_Path']
            img_path = os.path.join(self.img_dir, img_path.split('/')[-1])
            target_dx = data_df.iloc[idx]['DX2']
            subject_label = data_df.iloc[idx]['Subject_Label']  # 🔹 Subject_Label 추가
            
            target = torch.tensor([target_dx, subject_label], dtype=torch.long)  # 🔹 두 개의 레이블을 하나의 tensor로 묶음

            # 🔹 .pt 파일 로드
            try:
                tensorname = img_path.split('/')[-1]
                tensorname = tensorname.split('.')[0] + '.pt'
                tensor_path = os.path.join(self.img_dir, tensorname)
                img_tensor = torch.load(tensor_path)  # (C, H, W, D) 형식인지 확인 필요
                img = tio.Image(tensor=img_tensor, type=tio.INTENSITY)  # 🔹 (1, D, H, W) 형식으로 변환
            except Exception as e:
                raise ValueError(f"Error loading image {tensor_path}: {e}")

            # 🔹 TorchIO Subject 생성 (label을 (DX2, Subject_Label)로 설정)
            subject = tio.Subject(image=img, label=target)
            subjects.append(subject)

        # 🔹 TorchIO의 SubjectsDataset 초기화
        super().__init__(subjects)


class ADDdataset2D(Dataset):  
    def __init__(self, data_df, img_dir='/', disable= False):
        self.data_df = data_df
        self.img_dir = img_dir

        self.images = []
        self.labels = []

        # 🔥 tqdm 추가하여 로딩 진행률 표시
        for idx in tqdm(range(len(data_df)), desc="Loading dataset", unit="sample", disable = disable):
            img_path = data_df.iloc[idx]['New_Path']
            img_path = os.path.join(self.img_dir, img_path.split('/')[-1])
            target = data_df.iloc[idx]['DX2']
            target = torch.tensor(target, dtype=torch.long)

            # 🔹 .pt 파일 로드
            try:
                tensorname = img_path.split('/')[-1]
                tensorname = tensorname.split('.')[0] + '.pt'
                tensor_path = os.path.join(self.img_dir, tensorname)
                
                img_tensor = torch.load(tensor_path)  # 🔥 (C, H, W) 형태인지 확인 필요
                
                if img_tensor.ndim == 2:
                    img_tensor = img_tensor.unsqueeze(0)  # 🔥 (H, W) → (1, H, W)로 변환
                
            except Exception as e:
                raise ValueError(f"Error loading image {tensor_path}: {e}")

            self.images.append(img_tensor)
            self.labels.append(target)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        return self.images[idx], self.labels[idx]



class ADDdataset_lazy(SubjectsDataset):  # 🔹 SubjectsDataset 유지
    def __init__(self, data_df, transform=None, img_dir='/'):
        self.data_df = data_df
        self.transform = transform
        self.img_dir = img_dir
        subjects = []

        # 🔥 Lazy Loading: 이미지 데이터를 미리 로드하지 않고, 경로만 저장
        for idx in tqdm(range(len(data_df)), desc="Preparing dataset indices", unit="sample"):
            img_path = data_df.iloc[idx]['New_Path']
            tensorname = os.path.basename(img_path).split('.')[0] + '.pt'
            tensor_path = os.path.join(self.img_dir, tensorname)
            target = torch.tensor(data_df.iloc[idx]['DX2'], dtype=torch.long)

            # 🔹 Subject 객체 생성 (하지만 실제 데이터는 나중에 로드)
            subject = tio.Subject(
                image=tio.Image(tensor=torch.zeros(1, 1, 1, 1)),  # Placeholder (더미 데이터)
                label=target,
                tensor_path=tensor_path  # 실제 데이터 경로 저장
            )
            subjects.append(subject)

        # 🔹 TorchIO의 SubjectsDataset 초기화
        super().__init__(subjects)

    def __getitem__(self, idx):
        subject = super().__getitem__(idx)  # 🔥 TorchIO에서 Subject 가져오기

        # 🔥 Lazy Loading: 실제 데이터 로드
        tensor_path = subject["tensor_path"]  # 저장된 경로 가져오기
        try:
            img_tensor = torch.load(tensor_path)
            img = tio.Image(tensor=img_tensor, type=tio.INTENSITY)
            subject["image"] = img  # 🔥 Subject의 image를 실제 데이터로 교체
        except Exception as e:
            raise ValueError(f"Error loading image {tensor_path}: {e}")

        # 🔹 변환 적용 (있다면)
        if self.transform:
            subject = self.transform(subject)

        return subject
