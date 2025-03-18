import os
import torch
from pathlib import Path
from tqdm.auto import tqdm
from torch import nn, optim
from accelerate import Accelerator
from datasets import *
from sklearn.model_selection import GroupShuffleSplit
import pandas as pd
from torchio import SubjectsLoader
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report, f1_score, precision_score, recall_score
from torch.optim.lr_scheduler import ReduceLROnPlateau
import importlib
from models.model import *
import math
from PIL import Image
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
from torch.cuda.amp import GradScaler
from scipy.stats import entropy
class FocalLossMultiClass(nn.Module):
    def __init__(self, alpha=None, gamma=2.0, reduction='mean'):
        """
        alpha: Tensor of shape (num_classes,), e.g., [1.0, 2.0, 1.0]
        gamma: focusing parameter
        reduction: 'mean', 'sum', or 'none'
        """
        super(FocalLossMultiClass, self).__init__()
        if alpha is not None:
            self.alpha = alpha
        else:
            self.alpha = torch.tensor([1.0])  # default no weighting
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        # inputs: (N, C) logits
        # targets: (N,) class indices

        log_prob = F.log_softmax(inputs, dim=1)  # (N, C)
        prob = torch.exp(log_prob)  # (N, C)

        # Select prob and log_prob for the target class
        log_prob_target = log_prob.gather(1, targets.unsqueeze(1))  # (N,1)
        prob_target = prob.gather(1, targets.unsqueeze(1))          # (N,1)

        # Focal factor: (1 - p_t)^gamma
        focal_factor = (1 - prob_target) ** self.gamma

        # Apply alpha per sample
        if self.alpha.device != inputs.device:
            self.alpha = self.alpha.to(inputs.device)
        alpha_t = self.alpha[targets]  # (N,)
        focal_factor = focal_factor.squeeze() * alpha_t  # (N,)

        # Focal Loss
        loss = -focal_factor * log_prob_target.squeeze()  # (N,)

        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss
        
def get_model(model_name, module_name="models.model"):
    try:
        module = importlib.import_module(module_name)
        model_class = getattr(module, model_name)
        # return model_class(num_classes = 3)  # 생성자 인자는 필요에 맞게 조정
        return model_class()  # 생성자 인자는 필요에 맞게 조정
    except (ModuleNotFoundError, AttributeError):
        raise NameError(f"Model class '{model_name}' not found in module '{module_name}'!")

def cycle(dl):
    while True:
        for data in dl:
            yield data

def flatten_dict(d, parent_key='', sep='/'):
    items = []
    for k, v in d.items():
        new_key = f"{parent_key}{sep}{k}" if parent_key else k
        if isinstance(v, dict):
            items.extend(flatten_dict(v, new_key, sep=sep).items())
        elif isinstance(v, (int, float, str, bool)):  # 🔹 지원되는 데이터만 남김
            items.append((new_key, v))
    return dict(items)

def prepare_dataset(cfg):
    # ✅ 데이터 로드
    df = pd.read_csv(cfg['data']['data_info'])
    df['Acq Date'] = pd.to_datetime(df['Acq Date'])
    df['Subject_AcqDate'] = df['Subject'].astype(str) + "_" + df['Acq Date'].astype(str)

    # ✅ Subject 단위로 Train/Test Split
    unique_subjects = df['Subject'].drop_duplicates()
    gss = GroupShuffleSplit(test_size=0.2, random_state=cfg['experiment']['seed'])
    train_idx, test_idx = next(gss.split(unique_subjects, groups=unique_subjects))
    train_subjects = unique_subjects.iloc[train_idx]
    test_subjects = unique_subjects.iloc[test_idx]

    # ✅ Train Set (Transform 포함)
    train_df_all = df[df['Subject'].isin(train_subjects)]

    # ✅ Train/Validation Split (Subject 단위 유지)
    gss_val = GroupShuffleSplit(test_size=0.2, random_state=cfg['experiment']['seed'])
    unique_train_subjects = train_df_all['Subject'].drop_duplicates()
    train_idx, val_idx = next(gss_val.split(unique_train_subjects, groups=unique_train_subjects))
    final_train_subjects = unique_train_subjects.iloc[train_idx]
    val_subjects = unique_train_subjects.iloc[val_idx]

    train_df = train_df_all[train_df_all['Subject'].isin(final_train_subjects)].reset_index(drop=True)
    val_df = train_df_all[train_df_all['Subject'].isin(val_subjects)].reset_index(drop=True)

    # ✅ Test Set
    test_df = df[df['Subject'].isin(test_subjects)].reset_index(drop=True)

    # ✅ "clean" 모드: 가장 긴 Description만 유지
    if cfg['data']['data_stat'] == "clean":
        # 각 (Subject, Acq Date) 별로 Description 길이 계산
        for subset in [train_df, val_df, test_df]:
            subset['desc_len'] = subset['Description'].astype(str).str.len()

        # 가장 긴 Description만 남기기
        train_df = train_df.loc[train_df.groupby(['Subject', 'Acq Date'])['desc_len'].idxmax()].reset_index(drop=True)
        val_df = val_df.loc[val_df.groupby(['Subject', 'Acq Date'])['desc_len'].idxmax()].reset_index(drop=True)
        test_df = test_df.loc[test_df.groupby(['Subject', 'Acq Date'])['desc_len'].idxmax()].reset_index(drop=True)

        # 사용 완료된 컬럼 제거
        train_df.drop(columns='desc_len', inplace=True)
        val_df.drop(columns='desc_len', inplace=True)
        test_df.drop(columns='desc_len', inplace=True)

    return train_df, val_df, test_df




def prepare_dataset2(cfg):
    # ✅ 데이터 로드
    df = pd.read_csv(cfg['data']['data_info'])
    df['Acq Date'] = pd.to_datetime(df['Acq Date'])
    df['Subject_AcqDate'] = df['Subject'].astype(str) + "_" + df['Acq Date'].astype(str)

    # ✅ (Subject, Acq Date) 기준으로 Train/Test Split 수행
    unique_subject_date = df[['Subject', 'Acq Date']].drop_duplicates()
    gss = GroupShuffleSplit(test_size=0.2, random_state=cfg['experiment']['seed'])
    train_idx, test_idx = next(gss.split(unique_subject_date, groups=unique_subject_date['Subject']))
    train_subject_date = unique_subject_date.iloc[train_idx]
    test_subject_date = unique_subject_date.iloc[test_idx]

    # ✅ Train Set (Transform 포함)
    train_df_all = df.merge(train_subject_date, on=['Subject', 'Acq Date'])

    # ✅ Train/Validation Split 수행 (Subject 단위 유지)
    gss_val = GroupShuffleSplit(test_size=0.2, random_state=cfg['experiment']['seed'])
    train_idx, val_idx = next(gss_val.split(train_df_all, groups=train_df_all['Subject']))
    train_df = train_df_all.iloc[train_idx]
    val_df = train_df_all.iloc[val_idx]

    # ✅ Test Set (Transform 포함)
    test_df = df.merge(test_subject_date, on=['Subject', 'Acq Date'])

    # ✅ "clean" 모드인 경우, 마지막 Transform만 유지
    if cfg['data']['data_stat'] == "clean":
        train_df = train_df.sort_values(['Subject', 'Acq Date', 'Description']).groupby(['Subject', 'Acq Date']).last().reset_index()
        val_df = val_df.sort_values(['Subject', 'Acq Date', 'Description']).groupby(['Subject', 'Acq Date']).last().reset_index()
        test_df = test_df.sort_values(['Subject', 'Acq Date', 'Description']).groupby(['Subject', 'Acq Date']).last().reset_index()

    return train_df, val_df, test_df


def prepare_dataset1(cfg):
    # ✅ 데이터 로드
    df = pd.read_csv(cfg['data']['data_info'])
    df['Acq Date'] = pd.to_datetime(df['Acq Date'])
    df['Subject_AcqDate'] = df['Subject'].astype(str) + "_" + df['Acq Date'].astype(str)

    # ✅ (Subject_AcqDate) 기준으로 Train/Test Split 수행
    unique_subject_date = df[['Subject', 'Acq Date', 'Subject_AcqDate']].drop_duplicates()
    gss = GroupShuffleSplit(test_size=0.2, random_state=cfg['experiment']['seed'])
    train_idx, test_idx = next(gss.split(unique_subject_date, groups=unique_subject_date['Subject_AcqDate']))
    train_subject_date = unique_subject_date.iloc[train_idx]
    test_subject_date = unique_subject_date.iloc[test_idx]

    # ✅ Train Set (Transform 포함) → `Subject_AcqDate`도 포함
    train_df_all = df.merge(train_subject_date, on=['Subject', 'Acq Date', 'Subject_AcqDate'])

    # ✅ Train/Validation Split 수행 (Subject_AcqDate 단위 유지)
    gss_val = GroupShuffleSplit(test_size=0.2, random_state=cfg['experiment']['seed'])
    train_idx, val_idx = next(gss_val.split(train_df_all, groups=train_df_all['Subject_AcqDate']))
    train_df = train_df_all.iloc[train_idx]
    val_df = train_df_all.iloc[val_idx]

    # ✅ Test Set (Transform 포함) → `Subject_AcqDate`도 포함
    test_df = df.merge(test_subject_date, on=['Subject', 'Acq Date', 'Subject_AcqDate'])

    # ✅ "clean" 모드인 경우, 마지막 Transform만 유지
    if cfg['data']['data_stat'] == "clean":
        train_df = train_df.sort_values(['Subject', 'Acq Date', 'Description']).groupby(['Subject', 'Acq Date']).last().reset_index()
        val_df = val_df.sort_values(['Subject', 'Acq Date', 'Description']).groupby(['Subject', 'Acq Date']).last().reset_index()
        test_df = test_df.sort_values(['Subject', 'Acq Date', 'Description']).groupby(['Subject', 'Acq Date']).last().reset_index()

    return train_df, val_df, test_df

def init_weights_xavier(m):
    if isinstance(m, nn.Conv3d) or isinstance(m, nn.Linear):
        nn.init.xavier_uniform_(m.weight)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)

class Trainer:
    def __init__(
        self,
        cfg,
        adam_betas=(0.9, 0.99),
        fp16=True,
        split_batches=True,
        mode='train'
    ):
        super().__init__()
        # Accelerator 설정
        self.accelerator = Accelerator(
            split_batches=split_batches,
            mixed_precision='fp16' if fp16 else 'no',
            log_with="tensorboard",
            project_dir= cfg['experiment']['log_dir']
        )
        self.cfg = cfg
        cfg_flattened = flatten_dict(cfg)
        self.accelerator.init_trackers(cfg['experiment']['run_name'], config=cfg_flattened)
        # ViT 모델 설정
        self.model = get_model(cfg['model']['name'])
        self.model.apply(init_weights_xavier)
        # 옵티마이저 및 손실 함수 설정
        self.opt = optim.Adam(self.model.parameters(), lr=cfg['train']['learning_rate'], betas=adam_betas)
        self.scheduler = ReduceLROnPlateau(self.opt, mode='min', factor=0.8, patience=3, verbose=True, min_lr=cfg['train']['min_lr'])
        self.criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
        # alpha = torch.tensor([1.0, 2.0, 1.0])  # 클래스 1에 가중치 2배
        # self.criterion = FocalLossMultiClass(alpha=alpha, gamma=2.0)
        # 결과 저장 폴더 설정
        self.results_folder = Path(os.path.join(cfg['experiment']['log_dir'],cfg['experiment']['run_name']))
        self.results_folder.mkdir(exist_ok=True, parents=True)
        # Step Counter
        self.step = 0
        self.best_acc = 0.0
        self.train_num_steps = cfg['train']['steps']
        self.gradient_accumulate_every = cfg['train']['gradient_accumulation_steps']
        self.eval_every = cfg['train']['eval_every']
        self.save_checkpoint_every = cfg['train']['save_checkpoint_every']
        # Accelerator를 활용한 모델 및 옵티마이저 준비
        self.model, self.opt = self.accelerator.prepare(self.model, self.opt)
        # 직접 DDP 설정
         # 데이터 변환
        transform = tio.Compose([
        tio.ToCanonical(),
        tio.RandomFlip(axes=(0, 1, 2), flip_probability=0.5),
        tio.RandomAffine(
            scales=(0.95, 1.05),
            degrees=10,
            translation=5,
            isotropic=True,
            p=0.8
        ),
        tio.RescaleIntensity(
            out_min_max=(0, 1),
            percentiles=(0.5, 99.5)  # Removed invalid masking_method
        ),
        
        tio.RandomNoise(
            mean=0,
            std=0.015,
            p=0.3
        ),
        ])
        import warnings
        warnings.filterwarnings(
            "ignore",
            message="Using TorchIO images without a torchio.SubjectsLoader in PyTorch >= 2.3 might have unexpected consequences",
            module="torchio"
        )
        self.train_df, self.val_df, self.test_df = prepare_dataset(cfg= cfg)
        train_df = self.train_df
        val_df = self.val_df
        if mode != 'train':
            return
        # Custom Dataset 로딩
        train_set = ADDdataset(train_df, transform, cfg['data']['data_path'], disable=not self.accelerator.is_main_process)
        valid_set = ADDdataset(val_df, transform, cfg['data']['data_path'] ,disable=not self.accelerator.is_main_process)

        # DataLoader 설정
        train_dl = SubjectsLoader(
        train_set,
        batch_size=cfg['train']['batch_size'],
        shuffle=True,
        num_workers=cfg['data']['num_workers']
        )

        valid_dl = SubjectsLoader(
        valid_set,
        batch_size=cfg['train']['valid_batch_size'],
        shuffle=False,
        num_workers=cfg['data']['num_workers']
        )

        # DataLoader를 Accelerator에 맞게 준비
        self.train_dl = self.accelerator.prepare(train_dl)
        self.train_dl = cycle(self.train_dl)
        self.valid_dl = self.accelerator.prepare(valid_dl)
        dataset_size = len(train_dl.dataset)  # 전체 데이터 개수
        batch_size = train_dl.batch_size  # 프로세스별 배치 크기
        world_size = self.accelerator.num_processes  # 전체 프로세스 수 (GPU 개수)

        self.steps_per_epoch = math.ceil(dataset_size / (batch_size * world_size))  # 총 step 계산
        # self.steps_per_epoch = len(train_dl)  # DataLoader의 길이 기반으로 한 epoch 정의

    
    
    @property
    def device(self):
        return self.accelerator.device

    def save(self, milestone):
        if not self.accelerator.is_main_process:
            return

        data = {
            'step': self.step,
            'model': self.accelerator.get_state_dict(self.model),
            'opt': self.opt.state_dict()
        }

        torch.save(data, str(self.results_folder / f'model-{milestone}.pt'))

    def load(self, milestone):
        checkpoint_path = self.results_folder / f'model-{milestone}.pt'
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"❌ Checkpoint {checkpoint_path} not found!")

        data = torch.load(checkpoint_path, map_location=self.device)

        model_state_dict = data['model']

        # 🔥 `DistributedDataParallel`(DDP)로 감싸진 모델이면 `module.` prefix 추가
        model = self.model
        if isinstance(model, torch.nn.parallel.DistributedDataParallel):
            from collections import OrderedDict
            new_state_dict = OrderedDict()
            for key, value in model_state_dict.items():
                new_key = f"module.{key}" if not key.startswith("module.") else key
                new_state_dict[new_key] = value
            model_state_dict = new_state_dict  # 🔹 `module.` prefix 추가된 state_dict 사용

        model.load_state_dict(model_state_dict)
        self.opt.load_state_dict(data['opt'])
        self.step = data['step']

        self.accelerator.print(f"✅ Checkpoint loaded from {checkpoint_path} at step {self.step}")


    def train(self):
        accelerator = self.accelerator
        device = accelerator.device

        total_loss = 0.0
        total_correct = 0  # 🔥 Accuracy 계산을 위한 변수
        total_samples = 0

        with tqdm(initial=self.step, total=self.train_num_steps, disable=not accelerator.is_main_process) as pbar:
            while self.step < self.train_num_steps:
                for _ in range(self.gradient_accumulate_every):
                    subject_batch = next(self.train_dl)  # 🔹 TorchIO의 `Subject` 객체 반환

                    # 🔹 이미지와 레이블을 `Subject`에서 가져오기
                    images = subject_batch['image'][tio.DATA]  # (B, C, D, H, W) 형태의 Tensor
                    labels = subject_batch['label']

                    # 🔹 레이블이 `list`일 경우 `torch.Tensor`로 변환
                    if isinstance(labels, list):
                        labels = torch.tensor(labels, dtype=torch.long)

                    images, labels = images.to(device), labels.to(device)
                    # # 🔥 Mixup 적용
                    # lam = np.random.beta(0.4, 0.4)  # Beta 분포로 람다 샘플링
                    # batch_size = images.size(0)
                    # index = torch.randperm(batch_size).to(device)

                    # mixed_images = lam * images + (1 - lam) * images[index, :]
                    # labels_a, labels_b = labels, labels[index]
                    
                    with self.accelerator.autocast():
                        # outputs = self.model(mixed_images)
                        # loss = (lam * self.criterion(outputs, labels_a) + (1 - lam) * self.criterion(outputs, labels_b)) / self.gradient_accumulate_every
                        outputs = self.model(images)
                        loss = self.criterion(outputs, labels) / self.gradient_accumulate_every
                        total_loss += loss.item()  # 🔹 누적 Loss

                        # 🔥 Training Accuracy 계산
                        _, predictions = torch.max(outputs, 1)
                        total_correct += (predictions == labels).sum().item()
                        total_samples += labels.size(0)

                    self.accelerator.backward(loss)

                accelerator.clip_grad_norm_(self.model.parameters(), 1.0)
                accelerator.wait_for_everyone()
                self.opt.step()
                self.opt.zero_grad()
                self.step += 1

                if self.step % self.steps_per_epoch == 0:
                    # 🔹 Epoch 단위 평균 Loss 및 Accuracy 계산
                    avg_loss = total_loss / self.steps_per_epoch
                    avg_accuracy = total_correct / total_samples if total_samples > 0 else 0.0  # 🔹 division by zero 방지

                    if self.accelerator.is_main_process:
                        self.accelerator.log({
                            "Loss/train_loss": avg_loss,
                            "Acc/train_accuracy": avg_accuracy,  # 🔹 Training Accuracy 로깅 추가
                            "learning_rate": self.opt.param_groups[0]["lr"],
                            "step": self.step
                        }, step=self.step)

                    # 🔹 로그 남기고 나면 초기화
                    total_loss = 0.0
                    total_correct = 0
                    total_samples = 0

                if self.step % self.steps_per_epoch == 0:
                    self.evaluate()

                if self.step % self.save_checkpoint_every == 0:
                    self.save(self.step // self.save_checkpoint_every)

                # 🔹 ZeroDivisionError 방지
                train_accuracy = total_correct / total_samples if total_samples > 0 else 0.0
                pbar.set_description(f'Loss: {total_loss:.4E}, Train Acc: {train_accuracy:.4%} (Epoch Acc)')
                pbar.update(1)

        accelerator.print('Training Complete!')


  
    
    def evaluate(self):
        self.model.eval()
        total_correct = 0
        total_samples = 0
        total_loss = 0.0

        with torch.no_grad():
            for subject_batch in self.valid_dl:
                images = subject_batch['image'][tio.DATA]
                labels = subject_batch['label']

                if isinstance(labels, list):
                    labels = torch.tensor(labels, dtype=torch.long)

                images, labels = images.to(self.device), labels.to(self.device)

                outputs = self.model(images)
                loss = self.criterion(outputs, labels)  # 🔹 Loss 계산 추가
                total_loss += loss.item()

                _, predictions = torch.max(outputs, 1)
                total_correct += (predictions == labels).sum().item()
                total_samples += labels.size(0)

        accuracy = total_correct / total_samples
        avg_val_loss = total_loss / len(self.valid_dl)  # 🔹 평균 Loss 계산

        self.scheduler.step(avg_val_loss)
        
        if accuracy > self.best_acc:
            self.best_acc = accuracy
            self.accelerator.print(f"🏆 New best accuracy: {self.best_acc:.4%}, saving model...")
            self.save("best")
            
        # 🔥 TensorBoard에 Validation Loss & Accuracy 저장
        if self.accelerator.is_main_process:
            self.accelerator.log({
                "Loss/validation_loss": avg_val_loss,
                "Acc/validation_accuracy": accuracy
            }, step=self.step)

        # self.accelerator.print(f'🔍 Validation Accuracy: {accuracy:.4f}, Validation Loss: {avg_val_loss:.4f}')
    
    
    def inference2(self):
        test_df = self.test_df
        self.model.eval()
        y_true = []
        y_pred = []

        test_set = ADDdataset(test_df, transform=None, img_dir=self.cfg['data']['data_path'], disable=not self.accelerator.is_main_process)
        test_dl = SubjectsLoader(test_set, batch_size=self.cfg['train']['valid_batch_size'], shuffle=False, num_workers=self.cfg['data']['num_workers'])

        with torch.no_grad():
            for subject_batch in test_dl:
                images = subject_batch['image'][tio.DATA]
                labels = subject_batch['label']

                if isinstance(labels, list):
                    labels = torch.tensor(labels, dtype=torch.long)

                images, labels = images.to(self.device), labels.to(self.device)

                outputs = self.model(images)
                _, predictions = torch.max(outputs, 1)

                y_true.extend(labels.cpu().numpy())
                y_pred.extend(predictions.cpu().numpy())

        # Metrics 계산
        accuracy = accuracy_score(y_true, y_pred)
        macro_f1 = f1_score(y_true, y_pred, average='macro')
        weighted_f1 = f1_score(y_true, y_pred, average='weighted')

        # Classification Report
        class_report = classification_report(y_true, y_pred, target_names=["CN", "MCI", "Dementia"], output_dict=True)

        log_message = (
            f"🔍 Accuracy: {accuracy:.4f}\n"
            f"🔍 Macro Avg F1-score: {macro_f1:.6f}\n"
            f"🔍 Weighted Avg F1-score: {weighted_f1:.6f}\n"
            f"\n🔹 **Per-class metrics:**\n"
        )

        for class_name, metrics in class_report.items():
            if class_name in ["CN", "MCI", "Dementia"]:
                class_metrics = (
                    f"{class_name}:\n"
                    f"  Precision: {metrics['precision']:.4f}\n"
                    f"  Recall: {metrics['recall']:.4f}\n"
                    f"  F1-score: {metrics['f1-score']:.4f}\n"
                    f"  Support: {metrics['support']}\n"
                )
                log_message += class_metrics

        # 콘솔 출력
        self.accelerator.print(log_message)

        # txt 파일 저장
        with open(os.path.join(self.results_folder,"inference_results.txt"), "w", encoding="utf-8") as f:
            f.write(log_message)

        # Confusion Matrix 계산 및 저장
        cm = confusion_matrix(y_true, y_pred)
        class_names = ["CN", "MCI", "Dementia"]

        plt.figure(figsize=(8,6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
        plt.ylabel('Actual')
        plt.xlabel('Predicted')
        plt.title('Confusion Matrix')

        confusion_path = os.path.join(self.results_folder, "confusion_matrix.png")
        plt.savefig(confusion_path)
        plt.close()

        # Confusion matrix 이미지 로드 및 accelerator를 통해 이미지 로깅
        # confusion_image = Image.open(confusion_path)

        if self.accelerator.is_main_process:
            self.accelerator.log({
                "Acc/test_accuracy": accuracy,
                "Acc/macro_f1": macro_f1,
                "Acc/weighted_f1": weighted_f1
            }, step=self.step)
            
   
    def inference(self):
        # 예: train_df를 사용하고 싶다면, 아래처럼 변경
        # data_df = self.train_df  
        # 지금은 test_df 예시 그대로 둠
        data_df = self.test_df  
        self.model.eval()
        feature_extractor = FeatureExtractor(self.model)

        y_true = []
        y_pred = []
        all_features = []
        all_labels = []
        all_preds = []
        all_correct = []
        all_subjects = []
        all_acq_dates = []

        subject_preds = {}

        # 여러 배치를 순회하면서 틀린 샘플 인덱스를 누적
        incorrect_indices = []

        # ----------------------------------------------------
        # Dataset / Dataloader 준비 (train_df를 쓰고 싶다면 교체)
        # ----------------------------------------------------
        inference_set = ADDdataset(
            data_df, 
            transform=None,
            img_dir=self.cfg['data']['data_path'],
            disable=not self.accelerator.is_main_process
        )
        inference_dl = SubjectsLoader(
            inference_set,
            batch_size=self.cfg['train']['valid_batch_size'],
            shuffle=False,
            num_workers=self.cfg['data']['num_workers']
        )

        with torch.no_grad():
            for i, subject_batch in enumerate(inference_dl):
                images = subject_batch['image'][tio.DATA]
                labels = subject_batch['label']

                # 배치별 DataFrame 인덱싱
                start_idx = i * self.cfg['train']['valid_batch_size']
                end_idx = start_idx + len(labels)
                batch_df = data_df.iloc[start_idx:end_idx]

                # 'Subject', 'Acq Date' 컬럼이 있다고 가정
                subjects = batch_df['Subject'].values
                dates = batch_df['Acq Date'].values

                if isinstance(labels, list):
                    labels = torch.tensor(labels, dtype=torch.long)

                images, labels = images.to(self.device), labels.to(self.device)

                # -------------------------
                # 1) Feature 추출
                # -------------------------
                features = feature_extractor(images)
                all_features.append(features.cpu().numpy())

                # -------------------------
                # 2) 모델 Forward & 예측
                # -------------------------
                outputs = self.model(images)
                _, predictions = torch.max(outputs, 1)

                # 정답 여부
                is_correct = (predictions == labels).cpu().numpy()

                # -------------------------
                # 샘플 레벨 정보 저장
                # -------------------------
                y_true.extend(labels.cpu().numpy())
                y_pred.extend(predictions.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                all_preds.extend(predictions.cpu().numpy())
                all_correct.extend(is_correct)
                all_subjects.extend(subjects)
                all_acq_dates.extend(dates)

                # -------------------------
                # 틀린 예측 인덱스 누적
                # -------------------------
                # (1) batch_df가 비어있지 않은지 검사
                if len(batch_df) > 0:
                    # (2) 틀린 항목 마스크 계산
                    incorrect_mask = (predictions != labels)
                    # (3) 틀린 항목이 하나라도 있으면 처리
                    if incorrect_mask.any():
                        incorrect_indices.extend(
                            batch_df.iloc[incorrect_mask.cpu().numpy()].index.tolist()
                        )

                # -------------------------
                # Subject 레벨 기록
                # -------------------------
                for subj, date, lbl, pred in zip(subjects, dates,
                                                labels.cpu().numpy(),
                                                predictions.cpu().numpy()):
                    key = (subj, date)
                    if key not in subject_preds:
                        subject_preds[key] = {
                            "preds": [],
                            "true_label": lbl
                        }
                    subject_preds[key]["preds"].append(pred)

        # ----------------------------------------------------
        # (1) 샘플 레벨 지표 계산
        # ----------------------------------------------------
        accuracy = accuracy_score(y_true, y_pred)
        macro_f1 = f1_score(y_true, y_pred, average='macro')
        weighted_f1 = f1_score(y_true, y_pred, average='weighted')

        # ----------------------------------------------------
        # (2) Subject 레벨 지표 계산 (Majority Voting)
        # ----------------------------------------------------
        subject_true, subject_pred = [], []
        for key, val in subject_preds.items():
            preds = val["preds"]
            true_label = val["true_label"]
            majority_pred = max(set(preds), key=preds.count)

            subject_true.append(true_label)
            subject_pred.append(majority_pred)

        subject_accuracy = accuracy_score(subject_true, subject_pred)
        subject_macro_f1 = f1_score(subject_true, subject_pred, average='macro')
        subject_weighted_f1 = f1_score(subject_true, subject_pred, average='weighted')

        # ----------------------------------------------------
        # Feature 및 메타데이터 저장 (원하는 대로 경로 조정)
        # ----------------------------------------------------
        all_features = np.vstack(all_features)
        metadata_df = pd.DataFrame({
            "Subject": all_subjects,
            "Acq Date": all_acq_dates,
            "True Label": all_labels,
            "Pred Label": all_preds,
            "Is Correct": all_correct
        })

        feature_save_path = os.path.join(self.results_folder, "test_embeddings.npy")
        metadata_save_path = os.path.join(self.results_folder, "test_metadata.csv")

        np.save(feature_save_path, all_features)
        metadata_df.to_csv(metadata_save_path, index=False)

        # (추가) DataFrame 전체 저장
        full_df_save_path = os.path.join(self.results_folder, "full_dataframe.csv")
        data_df.to_csv(full_df_save_path, index=False)
        print(f"🔹 Full DataFrame saved to {full_df_save_path}")

        # ----------------------------------------------------
        # 샘플 레벨 Classification Report
        # ----------------------------------------------------
        sample_class_report = classification_report(
            y_true, y_pred,
            target_names=["CN", "MCI", "Dementia"],
            output_dict=True
        )

        # ----------------------------------------------------
        # Subject 레벨 Classification Report
        # ----------------------------------------------------
        subject_class_report = classification_report(
            subject_true, subject_pred,
            target_names=["CN", "MCI", "Dementia"],
            output_dict=True
        )

        # 로그 메시지 예시
        log_message = (
            f"🔍 Sample-level Accuracy: {accuracy:.4f}\n"
            f"🔍 Sample-level Macro F1: {macro_f1:.6f}\n"
            f"🔍 Sample-level Weighted F1: {weighted_f1:.6f}\n\n"
            f"🔍 Subject-level Accuracy: {subject_accuracy:.4f}\n"
            f"🔍 Subject-level Macro F1: {subject_macro_f1:.6f}\n"
            f"🔍 Subject-level Weighted F1: {subject_weighted_f1:.6f}\n"
            f"\n🔹 **Subject-level Per-class metrics:**\n"
        )

        for class_name, metrics in subject_class_report.items():
            if class_name in ["CN", "MCI", "Dementia"]:
                class_metrics = (
                    f"{class_name}:\n"
                    f"  Precision: {metrics['precision']:.4f}\n"
                    f"  Recall: {metrics['recall']:.4f}\n"
                    f"  F1-score: {metrics['f1-score']:.4f}\n"
                    f"  Support: {metrics['support']}\n"
                )
                log_message += class_metrics

        self.accelerator.print(log_message)

        # 결과 텍스트 저장
        with open(os.path.join(self.results_folder, "inference_results.txt"), "w", encoding="utf-8") as f:
            f.write(log_message)

        # ----------------------------------------------------
        # 혼동행렬 (Subject 레벨) 저장 (matplotlib)
        # ----------------------------------------------------
        cm = confusion_matrix(subject_true, subject_pred)
        class_names = ["CN", "MCI", "Dementia"]

        plt.figure(figsize=(6, 5))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=class_names, yticklabels=class_names)
        plt.ylabel('Actual')
        plt.xlabel('Predicted')
        plt.title('Subject-level Confusion Matrix')

        confusion_path = os.path.join(self.results_folder, "confusion_matrix.png")
        plt.savefig(confusion_path)
        plt.close()

        # (옵션) Accelerator 로그
        if self.accelerator.is_main_process:
            self.accelerator.log({
                "Acc/sample_test_accuracy": accuracy,
                "Acc/sample_macro_f1": macro_f1,
                "Acc/sample_weighted_f1": weighted_f1,
                "Acc/subject_test_accuracy": subject_accuracy,
                "Acc/subject_macro_f1": subject_macro_f1,
                "Acc/subject_weighted_f1": subject_weighted_f1
            }, step=self.step)

        # (옵션) 틀린 샘플 CSV로 저장
        if incorrect_indices:
            incorrect_df = data_df.loc[incorrect_indices]
            incorrect_csv_path = os.path.join(self.results_folder, "incorrect_predictions.csv")
            incorrect_df.to_csv(incorrect_csv_path, index=False)
            print(f"🔹 Incorrect predictions saved to {incorrect_csv_path}")
        else:
            print("🔹 No incorrect predictions found.")

        return accuracy, subject_accuracy






    
    def inference_2class(self):
        self.model.eval()
        y_true, y_pred = [], []
        subject_preds = {}
        incorrect_indices = []

        test_set = ADDdataset(self.test_df, transform=None, img_dir=self.cfg['data']['data_path'], disable=not self.accelerator.is_main_process)
        test_dl = SubjectsLoader(test_set, batch_size=self.cfg['train']['valid_batch_size'], shuffle=False, num_workers=self.cfg['data']['num_workers'])

        with torch.no_grad():
            for i, subject_batch in enumerate(test_dl):
                images = subject_batch['image'][tio.DATA]
                labels = subject_batch['label']

                start_idx = i * self.cfg['train']['valid_batch_size']
                end_idx = start_idx + len(labels)
                batch_df = self.test_df.iloc[start_idx:end_idx]

                subjects = batch_df['Subject'].values
                dates = batch_df['Acq Date'].values

                images, labels = images.to(self.device), labels.to(self.device)
                outputs = self.model(images)
                _, predictions = torch.max(outputs, 1)

                y_true.extend(labels.cpu().numpy())
                y_pred.extend(predictions.cpu().numpy())

                for subj, date, pred in zip(subjects, dates, predictions.cpu().numpy()):
                    key = (subj, date)
                    if key not in subject_preds:
                        subject_preds[key] = []
                    subject_preds[key].append(pred)

                incorrect_mask = predictions != labels
                if incorrect_mask.any():
                    incorrect_indices.extend(batch_df.iloc[incorrect_mask.cpu().numpy()].index.tolist())

        # ✅ Sample-level Accuracy 계산
        sample_accuracy = accuracy_score(y_true, y_pred)
        sample_macro_f1 = f1_score(y_true, y_pred, average='macro')
        sample_weighted_f1 = f1_score(y_true, y_pred, average='weighted')

        # ✅ Majority Voting 적용 (Subject-level Accuracy 계산)
        subject_level_preds = {key: max(set(preds), key=preds.count) for key, preds in subject_preds.items()}
        subject_true = [y_true[i] for i, key in enumerate(subject_preds.keys())]
        subject_pred = list(subject_level_preds.values())

        subject_accuracy = accuracy_score(subject_true, subject_pred)
        subject_macro_f1 = f1_score(subject_true, subject_pred, average='macro')
        subject_weighted_f1 = f1_score(subject_true, subject_pred, average='weighted')

        class_report = classification_report(subject_true, subject_pred, target_names=["CN", "Dementia"], output_dict=True)

        log_message = (
            f"🔍 Sample-level Accuracy: {sample_accuracy:.4f}\n"
            f"🔍 Sample-level Macro Avg F1-score: {sample_macro_f1:.6f}\n"
            f"🔍 Sample-level Weighted Avg F1-score: {sample_weighted_f1:.6f}\n"
            f"\n🔍 Subject-level Accuracy: {subject_accuracy:.4f}\n"
            f"🔍 Subject-level Macro Avg F1-score: {subject_macro_f1:.6f}\n"
            f"🔍 Subject-level Weighted Avg F1-score: {subject_weighted_f1:.6f}\n"
            f"\n🔹 **Per-class metrics:**\n"
        )

        for class_name, metrics in class_report.items():
            if class_name in ["CN", "Dementia"]:
                class_metrics = (
                    f"{class_name}:\n"
                    f"  Precision: {metrics['precision']:.4f}\n"
                    f"  Recall: {metrics['recall']:.4f}\n"
                    f"  F1-score: {metrics['f1-score']:.4f}\n"
                    f"  Support: {metrics['support']}\n"
                )
                log_message += class_metrics

        self.accelerator.print(log_message)

        results_path = os.path.join(self.results_folder, "inference_results.txt")
        with open(results_path, "w", encoding="utf-8") as f:
            f.write(log_message)

        test_csv_path = os.path.join(self.results_folder, "test_data.csv")
        self.test_df.to_csv(test_csv_path, index=False)

        incorrect_df = self.test_df.loc[incorrect_indices]
        incorrect_csv_path = os.path.join(self.results_folder, "incorrect_predictions.csv")
        incorrect_df.to_csv(incorrect_csv_path, index=False)

        cm = confusion_matrix(subject_true, subject_pred)
        class_names = ["CN", "Dementia"]

        plt.figure(figsize=(6,5))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
        plt.ylabel('Actual')
        plt.xlabel('Predicted')
        plt.title('Confusion Matrix')

        confusion_path = os.path.join(self.results_folder, "confusion_matrix.png")
        plt.savefig(confusion_path)
        plt.close()

        if self.accelerator.is_main_process:
            self.accelerator.log({
                "Acc/sample_test_accuracy": sample_accuracy,
                "Acc/sample_macro_f1": sample_macro_f1,
                "Acc/sample_weighted_f1": sample_weighted_f1,
                "Acc/subject_test_accuracy": subject_accuracy,
                "Acc/subject_macro_f1": subject_macro_f1,
                "Acc/subject_weighted_f1": subject_weighted_f1
            }, step=self.step)

        return sample_accuracy, subject_accuracy