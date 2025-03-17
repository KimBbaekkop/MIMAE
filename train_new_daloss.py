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
        # 옵티마이저 및 손실 함수 설정
        self.opt = optim.Adam(self.model.parameters(), lr=cfg['train']['learning_rate'], betas=adam_betas)
        self.scheduler = ReduceLROnPlateau(self.opt, mode='min', factor=0.8, patience=5, verbose=True, min_lr=cfg['train']['min_lr'])
        self.criterion = nn.CrossEntropyLoss()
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
        train_df, val_df, self.test_df = prepare_dataset(cfg= cfg)
        if mode != 'train':
            return
        # Custom Dataset 로딩
        train_set = ADDdataset_subj(train_df, transform, cfg['data']['data_path'], disable=not self.accelerator.is_main_process)
        valid_set = ADDdataset_subj(val_df, transform, cfg['data']['data_path'] ,disable=not self.accelerator.is_main_process)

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
        total_class_loss = 0.0  # 🔹 Classification Loss 로깅
        total_domain_loss = 0.0  # 🔹 Domain Loss 로깅
        total_correct = 0
        total_samples = 0

        # 🔹 Domain loss용 criterion 추가
        criterion_domain = nn.CrossEntropyLoss(ignore_index=-1)

        with tqdm(initial=self.step, total=self.train_num_steps, disable=not accelerator.is_main_process) as pbar:
            while self.step < self.train_num_steps:
                for _ in range(self.gradient_accumulate_every):
                    subject_batch = next(self.train_dl)

                    # 🔹 데이터 로드
                    images = subject_batch['image'][tio.DATA]
                    labels = subject_batch['label']
                    dx2_labels = labels[:, 0]  # Class labels
                    subject_labels = labels[:, 1]  # Domain labels

                    dx2_labels = dx2_labels.to(device)
                    subject_labels = subject_labels.to(device)
                    images = images.to(device)
                    
                    # 🔹 Lambda 증가 스케줄링
                    max_steps = self.train_num_steps
                    λ = 2 / (1 + math.exp(-10 * (self.step / (max_steps)))) - 1
                    # λ = 2

                    with self.accelerator.autocast():
                        # 모델 예측 (Gradient Reversal 적용)
                        class_outputs, domain_outputs = self.model(images, lambd=λ)

                        # 🔹 Classification Loss
                        loss_class = self.criterion(class_outputs, dx2_labels)

                        # 🔹 Domain Loss
                        loss_domain = criterion_domain(domain_outputs, subject_labels)

                        # 🔹 최종 Loss
                        loss = (1-λ) * loss_class + λ * loss_domain

                        total_loss += loss.item()
                        total_class_loss += loss_class.item()
                        total_domain_loss += loss_domain.item()

                        # 🔥 Classification Accuracy 계산
                        _, predictions = torch.max(class_outputs, 1)
                        total_correct += (predictions == dx2_labels).sum().item()
                        total_samples += dx2_labels.size(0)

                    self.accelerator.backward(loss)

                accelerator.clip_grad_norm_(self.model.parameters(), 1.0)
                accelerator.wait_for_everyone()
                self.opt.step()
                self.opt.zero_grad()
                self.step += 1

                if self.step % self.steps_per_epoch == 0:
                    # 🔹 Epoch 단위 평균 Loss 및 Accuracy 계산
                    avg_loss = total_loss / self.steps_per_epoch
                    avg_class_loss = total_class_loss / self.steps_per_epoch
                    avg_domain_loss = total_domain_loss / self.steps_per_epoch
                    avg_accuracy = total_correct / total_samples if total_samples > 0 else 0.0

                    if self.accelerator.is_main_process:
                        self.accelerator.log({
                            "Loss/total_loss": avg_loss,  # 🔹 참고용 Total Loss
                            "Loss/classification_loss": avg_class_loss,  # 🔹 Classification Loss
                            "Loss/domain_loss": avg_domain_loss,  # 🔹 Domain Loss (증가해야 정상)
                            "Acc/train_accuracy": avg_accuracy,
                            "Lambda": λ,
                            "learning_rate": self.opt.param_groups[0]["lr"],
                            "step": self.step
                        }, step=self.step)

                    # 🔹 로그 초기화
                    total_loss = 0.0
                    total_class_loss = 0.0
                    total_domain_loss = 0.0
                    total_correct = 0
                    total_samples = 0

                if self.step % self.steps_per_epoch == 0:
                    self.evaluate()

                if self.step % self.save_checkpoint_every == 0:
                    self.save(self.step // self.save_checkpoint_every)

                # 🔹 ZeroDivisionError 방지
                train_accuracy = total_correct / total_samples if total_samples > 0 else 0.0
                pbar.set_description(f'Loss (Total): {total_loss:.4E}, Class Loss: {total_class_loss:.4E}, Domain Loss: {total_domain_loss:.4E}, Train Acc: {train_accuracy:.4%}, λ: {λ:.4f}')
                pbar.update(1)

        accelerator.print('Training Complete!')

    
    def evaluate(self):
        self.model.eval()
        total_correct = 0
        total_samples = 0
        total_class_loss = 0.0  # 🔹 Classification Loss만 기록
        criterion_domain = nn.CrossEntropyLoss()  # Domain Loss는 평가에서 제외

        with torch.no_grad():
            for subject_batch in self.valid_dl:
                images = subject_batch['image'][tio.DATA]
                labels = subject_batch['label']
                dx2_labels = labels[:, 0]  # 🔥 Class labels만 사용
                dx2_labels = dx2_labels.to(self.device)
                images = images.to(self.device)

                # 모델 예측 (λ = 1.0 사용)
                class_outputs, _ = self.model(images, lambd=1.0)

                # 🔹 Classification Loss만 사용
                loss_class = self.criterion(class_outputs, dx2_labels)
                total_class_loss += loss_class.item()

                # 🔥 Validation Accuracy (DX2 기준)
                _, predictions = torch.max(class_outputs, 1)
                total_correct += (predictions == dx2_labels).sum().item()
                total_samples += dx2_labels.size(0)

        accuracy = total_correct / total_samples if total_samples > 0 else 0.0
        avg_val_loss = total_class_loss / len(self.valid_dl)  # 🔹 Classification Loss만 사용

        self.scheduler.step(avg_val_loss)  # 🔥 Scheduler는 Classification Loss 기준으로 업데이트

        if accuracy > self.best_acc:
            self.best_acc = accuracy
            self.accelerator.print(f"🏆 New best accuracy: {self.best_acc:.4%}, saving model...")
            self.save("best")

        # 🔥 TensorBoard에 Validation Loss & Accuracy 저장
        if self.accelerator.is_main_process:
            self.accelerator.log({
                "Loss/validation_classification_loss": avg_val_loss,  # 🔥 Classification Loss만 저장
                "Acc/validation_accuracy": accuracy
            }, step=self.step)

        
    
    
            
   
    def inference(self):
        test_df = self.test_df
        self.model.eval()
        feature_extractor = FeatureExtractor(self.model)  # Feature 추출 모델 생성

        y_true = []
        y_pred = []
        all_features = []
        all_labels = []
        all_preds = []
        all_correct = []

        test_set = ADDdataset_subj(test_df, transform=None, img_dir=self.cfg['data']['data_path'], disable=not self.accelerator.is_main_process)
        test_dl = SubjectsLoader(test_set, batch_size=self.cfg['train']['valid_batch_size'], shuffle=False, num_workers=self.cfg['data']['num_workers'])

        with torch.no_grad():
            for subject_batch in test_dl:
                images = subject_batch['image'][tio.DATA]
                labels = subject_batch['label']

                # 🔹 DX2와 Subject_Label 분리
                dx2_labels = labels[:, 0]  # 🔥 Class labels만 사용
                subject_labels = labels[:, 1]  # Domain labels (사용 X)

                if isinstance(dx2_labels, list):
                    dx2_labels = torch.tensor(dx2_labels, dtype=torch.long)

                images, dx2_labels = images.to(self.device), dx2_labels.to(self.device)

                # Feature 추출
                features = feature_extractor(images)  # fc1 embedding 출력
                all_features.append(features.cpu().numpy())

                # 🔹 모델 예측 (Domain Output 무시, Classification Output만 사용)
                class_outputs, _ = self.model(images, lambd=0.0)  # 🔹 λ=0.0으로 설정해 domain classifier 영향 제거
                _, predictions = torch.max(class_outputs, 1)  # 🔥 (batch_size,) 형태의 predictions 반환

                # 🔹 정답 여부 확인 (🔥 크기 맞춤)
                is_correct = (predictions == dx2_labels).cpu().numpy()  # (batch_size,)

                # 저장할 정보
                y_true.extend(dx2_labels.cpu().numpy())  # 🔹 DX2 labels만 사용
                y_pred.extend(predictions.cpu().numpy())
                all_labels.extend(dx2_labels.cpu().numpy())  # 🔹 Subject labels 제거
                all_preds.extend(predictions.cpu().numpy())
                all_correct.extend(is_correct)

        # Feature 저장 (feature, 정답, 예측, 정답 여부 포함)
        all_features = np.vstack(all_features)  # 리스트를 numpy array로 변환
        metadata = np.column_stack((all_labels, all_preds, all_correct))  # (label, pred, is_correct) 합치기

        feature_save_path = os.path.join(self.results_folder, "test_embeddings.npy")
        metadata_save_path = os.path.join(self.results_folder, "test_metadata.npy")

        np.save(feature_save_path, all_features)
        np.save(metadata_save_path, metadata)

        print(f"🔹 Features saved to {feature_save_path}")
        print(f"🔹 Metadata saved to {metadata_save_path}")

        # 성능 지표 계산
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
        with open(os.path.join(self.results_folder, "inference_results.txt"), "w", encoding="utf-8") as f:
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

        if self.accelerator.is_main_process:
            self.accelerator.log({
                "Acc/test_accuracy": accuracy,
                "Acc/macro_f1": macro_f1,
                "Acc/weighted_f1": weighted_f1
            }, step=self.step)






    def inference_2class3(self):
        self.model.eval()
        y_true, y_pred = [], []
        subject_preds = {}
        incorrect_indices = []

        test_set = ADDdataset_subj(self.test_df, transform=None, img_dir=self.cfg['data']['data_path'], disable=not self.accelerator.is_main_process)
        test_dl = SubjectsLoader(test_set, batch_size=self.cfg['train']['valid_batch_size'], shuffle=False, num_workers=self.cfg['data']['num_workers'])

        with torch.no_grad():
            for i, subject_batch in enumerate(test_dl):
                images = subject_batch['image'][tio.DATA]
                labels = subject_batch['label']

                # ✅ DataLoader에서 가져온 batch의 index 범위를 이용해 Subject & Acq Date 가져오기
                start_idx = i * self.cfg['train']['valid_batch_size']
                end_idx = start_idx + len(labels)  # 현재 batch 크기에 맞게 인덱스 조정
                batch_df = self.test_df.iloc[start_idx:end_idx]  # 해당 batch에 대응하는 DataFrame

                subjects = batch_df['Subject'].values  # ✅ Subject 가져오기
                dates = batch_df['Acq Date'].values  # ✅ Acq Date 가져오기

                images, labels = images.to(self.device), labels.to(self.device)
                outputs = self.model(images)
                _, predictions = torch.max(outputs, 1)

                y_true.extend(labels.cpu().numpy())
                y_pred.extend(predictions.cpu().numpy())

                # ✅ Subject + Date 단위로 Majority Voting을 위한 Dictionary 구성
                for subj, date, pred in zip(subjects, dates, predictions.cpu().numpy()):
                    key = (subj, date)
                    if key not in subject_preds:
                        subject_preds[key] = []
                    subject_preds[key].append(pred)

                # ✅ 틀린 예측 저장
                incorrect_mask = predictions != labels
                if incorrect_mask.any():
                    incorrect_indices.extend(batch_df.iloc[incorrect_mask.cpu().numpy()].index.tolist())

        # ✅ Majority Voting 적용 (Transform이 있는 경우)
        subject_level_preds = {key: max(set(preds), key=preds.count) for key, preds in subject_preds.items()}
        subject_true = [y_true[i] for i, key in enumerate(subject_preds.keys())]
        subject_pred = list(subject_level_preds.values())

        # ✅ Subject 단위 Accuracy 평가
        accuracy = accuracy_score(subject_true, subject_pred)
        macro_f1 = f1_score(subject_true, subject_pred, average='macro')
        weighted_f1 = f1_score(subject_true, subject_pred, average='weighted')

        # ✅ Classification Report (CN, Dementia만 유지)
        class_report = classification_report(subject_true, subject_pred, target_names=["CN", "Dementia"], output_dict=True)

        log_message = (
            f"🔍 Subject-level Accuracy: {accuracy:.4f}\n"
            f"🔍 Macro Avg F1-score: {macro_f1:.6f}\n"
            f"🔍 Weighted Avg F1-score: {weighted_f1:.6f}\n"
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

        # ✅ 콘솔 출력
        self.accelerator.print(log_message)

        # ✅ 결과 파일 저장
        results_path = os.path.join(self.results_folder, "inference_results.txt")
        with open(results_path, "w", encoding="utf-8") as f:
            f.write(log_message)

        # ✅ 전체 test_df 저장
        test_csv_path = os.path.join(self.results_folder, "test_data.csv")
        self.test_df.to_csv(test_csv_path, index=False)

        # ✅ 틀린 예측 instance만 저장
        incorrect_df = self.test_df.loc[incorrect_indices]
        incorrect_csv_path = os.path.join(self.results_folder, "incorrect_predictions.csv")
        incorrect_df.to_csv(incorrect_csv_path, index=False)

        # ✅ Confusion Matrix 시각화 및 저장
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

        # ✅ TensorBoard 로깅
        if self.accelerator.is_main_process:
            self.accelerator.log({
                "Acc/test_accuracy": accuracy,
                "Acc/macro_f1": macro_f1,
                "Acc/weighted_f1": weighted_f1
            }, step=self.step)

        return accuracy

    def inference_2class(self):
        self.model.eval()
        y_true, y_pred = [], []
        subject_preds = {}
        incorrect_indices = []

        test_set = ADDdataset_subj(self.test_df, transform=None, img_dir=self.cfg['data']['data_path'], disable=not self.accelerator.is_main_process)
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


    def inference_2class1(self):
        self.model.eval()
        y_true, y_pred = [], []
        subject_preds = {}  # Softmax 확률값 저장하는 Dictionary
        incorrect_indices = []

        test_set = ADDdataset_subj(self.test_df, transform=None, img_dir=self.cfg['data']['data_path'], disable=not self.accelerator.is_main_process)
        test_dl = SubjectsLoader(test_set, batch_size=self.cfg['train']['valid_batch_size'], shuffle=False, num_workers=self.cfg['data']['num_workers'])

        with torch.no_grad():
            for i, subject_batch in enumerate(test_dl):
                images = subject_batch['image'][tio.DATA]
                labels = subject_batch['label']

                # ✅ DataLoader에서 가져온 batch의 index 범위를 이용해 Subject & Acq Date 가져오기
                start_idx = i * self.cfg['train']['valid_batch_size']
                end_idx = start_idx + len(labels)
                batch_df = self.test_df.iloc[start_idx:end_idx]

                subjects = batch_df['Subject'].values  # ✅ Subject 가져오기
                dates = batch_df['Acq Date'].values  # ✅ Acq Date 가져오기

                images, labels = images.to(self.device), labels.to(self.device)
                outputs = self.model(images)
                softmax_probs = F.softmax(outputs, dim=1)  # ✅ Softmax 확률값 계산
                _, predictions = torch.max(outputs, 1)

                y_true.extend(labels.cpu().numpy())
                y_pred.extend(predictions.cpu().numpy())

                # ✅ Subject + Date 단위로 Softmax 확률값 저장
                for subj, date, probs in zip(subjects, dates, softmax_probs.cpu().numpy()):
                    key = (subj, date)
                    if key not in subject_preds:
                        subject_preds[key] = []
                    subject_preds[key].append(probs)  # Softmax 확률값 저장

                # ✅ 틀린 예측 저장
                incorrect_mask = predictions != labels
                if incorrect_mask.any():
                    incorrect_indices.extend(batch_df.iloc[incorrect_mask.cpu().numpy()].index.tolist())

        # ✅ Confidence-Weighted Voting 적용: 평균 확률값을 이용한 최종 예측
        subject_level_preds = {key: np.mean(preds, axis=0) for key, preds in subject_preds.items()}  # Softmax 평균 계산
        subject_final_preds = {key: np.argmax(preds) for key, preds in subject_level_preds.items()}  # 최종 클래스 결정

        subject_true = [y_true[i] for i, key in enumerate(subject_preds.keys())]
        subject_pred = list(subject_final_preds.values())

        # ✅ Subject 단위 Accuracy 평가
        accuracy = accuracy_score(subject_true, subject_pred)
        macro_f1 = f1_score(subject_true, subject_pred, average='macro')
        weighted_f1 = f1_score(subject_true, subject_pred, average='weighted')

        # ✅ Classification Report (CN, Dementia만 유지)
        class_report = classification_report(subject_true, subject_pred, target_names=["CN", "Dementia"], output_dict=True)

        log_message = (
            f"🔍 Subject-level Accuracy: {accuracy:.4f}\n"
            f"🔍 Macro Avg F1-score: {macro_f1:.6f}\n"
            f"🔍 Weighted Avg F1-score: {weighted_f1:.6f}\n"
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

        # ✅ 콘솔 출력
        self.accelerator.print(log_message)

        # ✅ 결과 파일 저장
        results_path = os.path.join(self.results_folder, "inference_results.txt")
        with open(results_path, "w", encoding="utf-8") as f:
            f.write(log_message)

        # ✅ 전체 test_df 저장
        test_csv_path = os.path.join(self.results_folder, "test_data.csv")
        self.test_df.to_csv(test_csv_path, index=False)

        # ✅ 틀린 예측 instance만 저장
        incorrect_df = self.test_df.loc[incorrect_indices]
        incorrect_csv_path = os.path.join(self.results_folder, "incorrect_predictions.csv")
        incorrect_df.to_csv(incorrect_csv_path, index=False)

        # ✅ Confusion Matrix 시각화 및 저장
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

        # ✅ TensorBoard 로깅
        if self.accelerator.is_main_process:
            self.accelerator.log({
                "Acc/test_accuracy": accuracy,
                "Acc/macro_f1": macro_f1,
                "Acc/weighted_f1": weighted_f1
            }, step=self.step)

        return accuracy


  
    def inference_2class2(self):
        self.model.eval()
        y_true, y_pred = [], []
        subject_preds = {}
        incorrect_indices = []

        test_set = ADDdataset_subj(self.test_df, transform=None, img_dir=self.cfg['data']['data_path'], disable=not self.accelerator.is_main_process)
        test_dl = SubjectsLoader(test_set, batch_size=self.cfg['train']['valid_batch_size'], shuffle=False, num_workers=self.cfg['data']['num_workers'])

        with torch.no_grad():
            for i, subject_batch in enumerate(test_dl):
                images = subject_batch['image'][tio.DATA]
                labels = subject_batch['label']

                # ✅ Batch 인덱스로 Subject & Acq Date 가져오기
                start_idx = i * self.cfg['train']['valid_batch_size']
                end_idx = start_idx + len(labels)
                batch_df = self.test_df.iloc[start_idx:end_idx]

                subjects = batch_df['Subject'].values
                dates = batch_df['Acq Date'].values

                images, labels = images.to(self.device), labels.to(self.device)
                outputs = self.model(images)
                probs = F.softmax(outputs, dim=1)  # ✅ Softmax 확률값 계산
                _, predictions = torch.max(probs, 1)  # 가장 높은 확률값을 예측으로 사용

                y_true.extend(labels.cpu().numpy())
                y_pred.extend(predictions.cpu().numpy())

                # ✅ Subject + Date 단위로 확률값 저장
                for subj, date, prob in zip(subjects, dates, probs.cpu().numpy()):
                    key = (subj, date)
                    if key not in subject_preds:
                        subject_preds[key] = []
                    subject_preds[key].append(prob)  # 확률값 저장

                # ✅ 틀린 예측 저장
                incorrect_mask = predictions != labels
                if incorrect_mask.any():
                    incorrect_indices.extend(batch_df.iloc[incorrect_mask.cpu().numpy()].index.tolist())

        # ✅ 엔트로피 기반 필터링 적용
        subject_level_preds = {}

        for key, prob_list in subject_preds.items():
            prob_array = np.array(prob_list)  # 확률값 리스트 -> 배열 변환
            entropies = np.apply_along_axis(entropy, 1, prob_array)  # 엔트로피 계산
            reliable_indices = entropies < np.percentile(entropies, 75)  # 상위 25% 엔트로피 제거

            if np.sum(reliable_indices) > 0:
                reliable_probs = prob_array[reliable_indices]  # 신뢰할 수 있는 예측만 선택
            else:
                reliable_probs = prob_array  # 만약 제거할 것이 없다면 전체 사용

            avg_prob = np.mean(reliable_probs, axis=0)  # 남은 확률들의 평균
            subject_level_preds[key] = np.argmax(avg_prob)  # 최종 예측 결정

        subject_true = [y_true[i] for i, key in enumerate(subject_preds.keys())]
        subject_pred = list(subject_level_preds.values())

        # ✅ Subject 단위 Accuracy 평가
        accuracy = accuracy_score(subject_true, subject_pred)
        macro_f1 = f1_score(subject_true, subject_pred, average='macro')
        weighted_f1 = f1_score(subject_true, subject_pred, average='weighted')

        # ✅ Classification Report 생성 (CN, Dementia만 유지)
        class_report = classification_report(subject_true, subject_pred, target_names=["CN", "Dementia"], output_dict=True)

        log_message = (
            f"🔍 Subject-level Accuracy: {accuracy:.4f}\n"
            f"🔍 Macro Avg F1-score: {macro_f1:.6f}\n"
            f"🔍 Weighted Avg F1-score: {weighted_f1:.6f}\n"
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

        # ✅ 콘솔 출력
        self.accelerator.print(log_message)

        # ✅ 결과 파일 저장
        results_path = os.path.join(self.results_folder, "inference_results.txt")
        with open(results_path, "w", encoding="utf-8") as f:
            f.write(log_message)

        # ✅ 전체 test_df 저장
        test_csv_path = os.path.join(self.results_folder, "test_data.csv")
        self.test_df.to_csv(test_csv_path, index=False)

        # ✅ 틀린 예측 instance만 저장
        incorrect_df = self.test_df.loc[incorrect_indices]
        incorrect_csv_path = os.path.join(self.results_folder, "incorrect_predictions.csv")
        incorrect_df.to_csv(incorrect_csv_path, index=False)

        # ✅ Confusion Matrix 시각화 및 저장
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

        # ✅ TensorBoard 로깅
        if self.accelerator.is_main_process:
            self.accelerator.log({
                "Acc/test_accuracy": accuracy,
                "Acc/macro_f1": macro_f1,
                "Acc/weighted_f1": weighted_f1
            }, step=self.step)

        return accuracy

