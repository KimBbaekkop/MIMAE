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
from sklearn.metrics import classification_report, f1_score
import importlib
from models.model import *
import math
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
        
def get_model(model_name, module_name="models.model"):
    try:
        module = importlib.import_module(module_name)
        model_class = getattr(module, model_name)
        return model_class() 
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
    df = pd.read_csv(cfg['data']['data_info'])
    df['Acq Date'] = pd.to_datetime(df['Acq Date'])
    df['Subject_AcqDate'] = df['Subject'].astype(str) + "_" + df['Acq Date'].astype(str)

    unique_subjects = df['Subject'].drop_duplicates()
    gss = GroupShuffleSplit(test_size=0.2, random_state=cfg['experiment']['seed'])
    train_idx, test_idx = next(gss.split(unique_subjects, groups=unique_subjects))
    train_subjects = unique_subjects.iloc[train_idx]
    test_subjects = unique_subjects.iloc[test_idx]

    train_df_all = df[df['Subject'].isin(train_subjects)]

    gss_val = GroupShuffleSplit(test_size=0.2, random_state=cfg['experiment']['seed'])
    unique_train_subjects = train_df_all['Subject'].drop_duplicates()
    train_idx, val_idx = next(gss_val.split(unique_train_subjects, groups=unique_train_subjects))
    final_train_subjects = unique_train_subjects.iloc[train_idx]
    val_subjects = unique_train_subjects.iloc[val_idx]

    train_df = train_df_all[train_df_all['Subject'].isin(final_train_subjects)].reset_index(drop=True)
    val_df = train_df_all[train_df_all['Subject'].isin(val_subjects)].reset_index(drop=True)

    test_df = df[df['Subject'].isin(test_subjects)].reset_index(drop=True)

    if cfg['data']['data_stat'] == "clean":
        for subset in [train_df, val_df, test_df]:
            subset['desc_len'] = subset['Description'].astype(str).str.len()

        train_df = train_df.loc[train_df.groupby(['Subject', 'Acq Date'])['desc_len'].idxmax()].reset_index(drop=True)
        val_df = val_df.loc[val_df.groupby(['Subject', 'Acq Date'])['desc_len'].idxmax()].reset_index(drop=True)
        test_df = test_df.loc[test_df.groupby(['Subject', 'Acq Date'])['desc_len'].idxmax()].reset_index(drop=True)

        train_df.drop(columns='desc_len', inplace=True)
        val_df.drop(columns='desc_len', inplace=True)
        test_df.drop(columns='desc_len', inplace=True)

    print(f"Train Subjects: {train_df['Subject'].nunique()}")
    print(f"Validation Subjects: {val_df['Subject'].nunique()}")
    print(f"Test Subjects: {test_df['Subject'].nunique()}")
    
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
        adam_betas=(0.9, 0.95),
        fp16=True,
        split_batches=True,
        mode='train'
    ):
        super().__init__()
        self.accelerator = Accelerator(
            split_batches=split_batches,
            mixed_precision='fp16' if fp16 else 'no',
            log_with="tensorboard",
            project_dir= cfg['experiment']['log_dir']
        )
        self.cfg = cfg
        cfg_flattened = flatten_dict(cfg)
        self.accelerator.init_trackers(cfg['experiment']['run_name'], config=cfg_flattened)
        self.model = get_model(cfg['model']['name'])
        self.model.apply(init_weights_xavier)
        self.opt = optim.Adam(self.model.parameters(), lr=cfg['train']['learning_rate'], betas=adam_betas)
        self.criterion = nn.CrossEntropyLoss()
        self.results_folder = Path(os.path.join(cfg['experiment']['log_dir'],cfg['experiment']['run_name']))
        self.results_folder.mkdir(exist_ok=True, parents=True)
        self.step = 1
        self.best_acc = 0.0
        self.best_loss = 100
        self.train_num_steps = cfg['train']['steps']
        self.gradient_accumulate_every = cfg['train']['gradient_accumulation_steps']
        self.save_checkpoint_every = cfg['train']['save_checkpoint_every']
        self.model, self.opt = self.accelerator.prepare(self.model, self.opt)
        transform = None
        import warnings
        warnings.filterwarnings(
            "ignore",
            message="Using TorchIO images without a torchio.SubjectsLoader in PyTorch >= 2.3 might have unexpected consequences",
            module="torchio"
        )
        self.train_df, self.val_df, self.test_df = prepare_dataset(cfg=cfg)

        if mode == 'train':
            train_set = ADDdataset_bio(self.train_df, transform, cfg['data']['data_path'], disable=not self.accelerator.is_main_process, scaler_save_path=self.results_folder)
            valid_set = ADDdataset_bio(self.val_df, transform, cfg['data']['data_path'] ,disable=not self.accelerator.is_main_process, scaler_save_path=self.results_folder, use_existing_scaler=True)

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

            self.train_dl = self.accelerator.prepare(train_dl)
            self.train_dl = cycle(self.train_dl)
            self.valid_dl = self.accelerator.prepare(valid_dl)
            dataset_size = len(train_dl.dataset)
            batch_size = train_dl.batch_size
            world_size = self.accelerator.num_processes  

            self.steps_per_epoch = math.ceil(dataset_size / (batch_size * world_size)) 

    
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

        model = self.model
        if isinstance(model, torch.nn.parallel.DistributedDataParallel):
            from collections import OrderedDict
            new_state_dict = OrderedDict()
            for key, value in model_state_dict.items():
                new_key = f"module.{key}" if not key.startswith("module.") else key
                new_state_dict[new_key] = value
            model_state_dict = new_state_dict 

        model.load_state_dict(model_state_dict)
        self.opt.load_state_dict(data['opt'])
        self.step = data['step']

        self.accelerator.print(f"✅ Checkpoint loaded from {checkpoint_path} at step {self.step}")


    def train(self):
        accelerator = self.accelerator
        device = accelerator.device

        total_loss = 0.0
        total_correct = 0
        total_samples = 0

        with tqdm(initial=self.step, total=self.train_num_steps, disable=not accelerator.is_main_process, ncols=80) as pbar:
            while self.step <= self.train_num_steps:
                for _ in range(self.gradient_accumulate_every):
                    subject_batch = next(self.train_dl)

                    images = subject_batch['image'][tio.DATA]  # (B, C, D, H, W)
                    labels = subject_batch['label']
                    numerics = subject_batch['data'] 

                    if isinstance(labels, list):
                        labels = torch.tensor(labels, dtype=torch.long)

                    images, labels, numerics = images.to(device), labels.to(device), numerics.to(device)

                    with self.accelerator.autocast():
                        outputs = self.model(images, numerics) 
                        loss = self.criterion(outputs, labels) / self.gradient_accumulate_every
                        total_loss += loss.item()

                        _, predictions = torch.max(outputs, 1)
                        total_correct += (predictions == labels).sum().item()
                        total_samples += labels.size(0)

                    self.accelerator.backward(loss)

                accelerator.clip_grad_norm_(self.model.parameters(), 1.0)
                accelerator.wait_for_everyone()
                self.opt.step()
                self.opt.zero_grad()

                if self.step % self.steps_per_epoch == 0:
                    avg_loss = total_loss / self.steps_per_epoch
                    avg_accuracy = total_correct / total_samples if total_samples > 0 else 0.0

                    if self.accelerator.is_main_process:
                        self.accelerator.log({
                            "Loss/train_loss": avg_loss,
                            "Acc/train_accuracy": avg_accuracy,
                            "learning_rate": self.opt.param_groups[0]["lr"],
                            "step": self.step
                        }, step=self.step)

                    total_loss = 0.0
                    total_correct = 0
                    total_samples = 0

                if self.step % self.steps_per_epoch == 0:
                    self.evaluate()

                if self.step % self.save_checkpoint_every == 0:
                    self.save(self.step // self.save_checkpoint_every)

                train_accuracy = total_correct / total_samples if total_samples > 0 else 0.0
                pbar.set_description(f'Loss: {total_loss:.4E}, Train Acc: {train_accuracy:.4%} (Epoch Acc)')
                pbar.update(1)
                self.step += 1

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
                numerics = subject_batch['data']

                if isinstance(labels, list):
                    labels = torch.tensor(labels, dtype=torch.long)

                images, labels, numerics = images.to(self.device), labels.to(self.device), numerics.to(self.device)

                outputs = self.model(images, numerics)
                loss = self.criterion(outputs, labels)
                total_loss += loss.item()

                _, predictions = torch.max(outputs, 1)
                total_correct += (predictions == labels).sum().item()
                total_samples += labels.size(0)

        accuracy = total_correct / total_samples
        avg_val_loss = total_loss / len(self.valid_dl)

        if avg_val_loss < self.best_loss:
            self.best_loss = avg_val_loss
            self.accelerator.print(f"🏆 New best loss: {self.best_loss:.4E}, saving model...")
            self.save("best_loss")
        
        if accuracy > self.best_acc:
            self.best_acc = accuracy
            self.accelerator.print(f"🏆 New best accuracy: {self.best_acc:.4%}, saving model...")
            self.save("best")
            
        if self.accelerator.is_main_process:
            self.accelerator.log({
                "Loss/validation_loss": avg_val_loss,
                "Acc/validation_accuracy": accuracy
            }, step=self.step)

    
    def inference(self):
        data_df = self.test_df
        self.model.eval()

        inference_set = ADDdataset_bio(
            data_df,
            transform=None,
            img_dir=self.cfg['data']['data_path'],
            disable=not self.accelerator.is_main_process,
            scaler_save_path=self.results_folder,
            use_existing_scaler=True
        )
        inference_dl = SubjectsLoader(
            inference_set,
            batch_size=self.cfg['train']['valid_batch_size'],
            shuffle=False,
            num_workers=self.cfg['data']['num_workers']
        )

        y_true, y_pred = [], []
        _, all_labels, all_preds, all_correct = [], [], [], []
        all_subjects, all_acq_dates = [], []
        subject_preds = {}
        incorrect_indices = []
        all_probs = [] 
        with torch.no_grad():
            for i, subject_batch in enumerate(inference_dl):
                images = subject_batch['image'][tio.DATA]
                labels = subject_batch['label']
                numerics = subject_batch['data']

                start_idx = i * self.cfg['train']['valid_batch_size']
                end_idx = start_idx + len(labels)
                batch_df = data_df.iloc[start_idx:end_idx]

                subjects = batch_df['Subject'].values
                dates = batch_df['Acq Date'].values

                if isinstance(labels, list):
                    labels = torch.tensor(labels, dtype=torch.long)

                images, labels, numerics = images.to(self.device), labels.to(self.device), numerics.to(self.device)

                outputs = self.model(images, numerics)
                probs = torch.softmax(outputs, dim=1).cpu().numpy()  
                _, predictions = torch.max(outputs, 1)
                is_correct = (predictions == labels).cpu().numpy()

                y_true.extend(labels.cpu().numpy())
                y_pred.extend(predictions.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                all_preds.extend(predictions.cpu().numpy())
                all_correct.extend(is_correct)
                all_subjects.extend(subjects)
                all_acq_dates.extend(dates)
                all_probs.extend(probs) 

                if len(batch_df) > 0:
                    incorrect_mask = (predictions != labels)
                    if incorrect_mask.any():
                        incorrect_indices.extend(
                            batch_df.iloc[incorrect_mask.cpu().numpy()].index.tolist()
                        )

                for subj, date, lbl, pred in zip(subjects, dates,
                                                labels.cpu().numpy(),
                                                predictions.cpu().numpy()):
                    key = (subj, date)
                    if key not in subject_preds:
                        subject_preds[key] = {"preds": [], "true_label": lbl}
                    subject_preds[key]["preds"].append(pred)

        accuracy = accuracy_score(y_true, y_pred)
        macro_f1 = f1_score(y_true, y_pred, average='macro')
        weighted_f1 = f1_score(y_true, y_pred, average='weighted')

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

        probs_arr = np.array(all_probs)
        metadata_df = pd.DataFrame({
            "Subject": all_subjects,
            "Acq Date": all_acq_dates,
            "True Label": all_labels,
            "Pred Label": all_preds,
            "Is Correct": all_correct,
            "Prob_CN": probs_arr[:, 0],
            "Prob_MCI": probs_arr[:, 1],
            "Prob_AD": probs_arr[:, 2],
        })

        os.makedirs(self.results_folder, exist_ok=True)
        metadata_df.to_csv(os.path.join(self.results_folder, "test_metadata.csv"), index=False)
        data_df.to_csv(os.path.join(self.results_folder, "full_dataframe.csv"), index=False)

        subject_class_report = classification_report(
            subject_true, subject_pred, target_names=["CN", "MCI", "Dementia"], output_dict=True
        )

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
                log_message += (
                    f"{class_name}:\n"
                    f"  Precision: {metrics['precision']:.4f}\n"
                    f"  Recall: {metrics['recall']:.4f}\n"
                    f"  F1-score: {metrics['f1-score']:.4f}\n"
                    f"  Support: {metrics['support']}\n"
                )

        self.accelerator.print(log_message)
        with open(os.path.join(self.results_folder, "inference_results.txt"), "w", encoding="utf-8") as f:
            f.write(log_message)

        cm = confusion_matrix(subject_true, subject_pred)
        class_names = ["CN", "MCI", "Dementia"]

        reorder_index = [0, 1, 2]  
        reversed_index = reorder_index[::-1]
        cm_reordered = cm[reversed_index, :] 

        reversed_class_names = class_names[::-1]

        plt.figure(figsize=(6, 5))
        sns.heatmap(
            cm_reordered,
            annot=True,
            fmt='d',
            cmap='Blues',
            xticklabels=class_names,      
            yticklabels=reversed_class_names, 
            cbar=True,                   
            vmin=0,
            vmax=300                   
        )
        plt.ylabel('Actual')
        plt.xlabel('Predicted')
        plt.title('Subject-level Confusion Matrix')
        plt.tight_layout()

        plt.savefig(os.path.join(self.results_folder, "confusion_matrix.png"))
        plt.close()

        if self.accelerator.is_main_process:
            self.accelerator.log({
                "Acc/sample_test_accuracy": accuracy,
                "Acc/sample_macro_f1": macro_f1,
                "Acc/sample_weighted_f1": weighted_f1,
                "Acc/subject_test_accuracy": subject_accuracy,
                "Acc/subject_macro_f1": subject_macro_f1,
                "Acc/subject_weighted_f1": subject_weighted_f1
            }, step=self.step)

        if incorrect_indices:
            incorrect_meta = metadata_df.loc[incorrect_indices]
            incorrect_df = data_df.loc[incorrect_indices].copy()
            incorrect_df["Predicted Label"] = incorrect_meta["Pred Label"].values
            incorrect_df.to_csv(os.path.join(self.results_folder, "incorrect_predictions.csv"), index=False)
            print("🔹 Incorrect predictions saved.")
        else:
            print("🔹 No incorrect predictions found.")

        return accuracy, subject_accuracy
