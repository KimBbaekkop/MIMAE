import os
import torch
from pathlib import Path
from tqdm.auto import tqdm
from torch import nn, optim
from accelerate import Accelerator
from datasets import *
import pandas as pd
from torchio import SubjectsLoader
import importlib
from models.model import *
import math
import warnings
import joblib
from tqdm import tqdm
        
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
        elif isinstance(v, (int, float, str, bool)):  
            items.append((new_key, v))
    return dict(items)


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
            project_dir=cfg['experiment']['log_dir']
        )
        self.cfg = cfg
        cfg_flattened = flatten_dict(cfg)
        self.accelerator.init_trackers(cfg['experiment']['run_name'], config=cfg_flattened)
        self.model = get_model(cfg['model']['name']) 
        self.model.apply(init_weights_xavier)
        self.lr = cfg['train']['learning_rate']
        self.min_lr = cfg['train']['min_lr']
        self.data_len = cfg['train']['save_checkpoint_every']
        self.opt = optim.Adam(self.model.parameters(), lr=cfg['train']['learning_rate'], betas=adam_betas)
        self.results_folder = Path(os.path.join(cfg['experiment']['log_dir'], cfg['experiment']['run_name']))
        self.results_folder.mkdir(exist_ok=True, parents=True)
        self.best_loss = 100
        self.step = 1
        self.train_num_steps = cfg['train']['steps']
        self.gradient_accumulate_every = cfg['train']['gradient_accumulation_steps']
        self.save_checkpoint_every = cfg['train']['save_checkpoint_every']
        self.model, self.opt = self.accelerator.prepare(self.model, self.opt)

        warnings.filterwarnings(
            "ignore",
            message="Using TorchIO images without a torchio.SubjectsLoader in PyTorch >= 2.3 might have unexpected consequences",
            module="torchio"
        )

        self.train_df = pd.read_csv(self.cfg['data']['data_info'])

        if mode == 'train':
            train_set = ADDdataset_bio_nan(
                self.train_df, transform=None,
                img_dir=cfg['data']['data_path'],
                disable=not self.accelerator.is_main_process,
                scaler_save_path=self.results_folder,
            )
            train_dl = SubjectsLoader(
                train_set,
                batch_size=cfg['train']['batch_size'],
                shuffle=True if mode == 'train' else False,
                num_workers=cfg['data']['num_workers']
            )
            self.dataset_size = len(train_dl.dataset)
            self.train_dl = self.accelerator.prepare(train_dl)
            if mode == 'train':
                self.train_dl = cycle(self.train_dl)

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


    def train(self, mode):
        accelerator = self.accelerator
        device = accelerator.device

        total_loss = 0.0
        total_masked = 0
        best_loss = float('inf') 

        with tqdm(initial=self.step, total=self.train_num_steps, disable=not accelerator.is_main_process) as pbar:
            while self.step <= self.train_num_steps:
                for _ in range(self.gradient_accumulate_every):
                    subject_batch = next(self.train_dl)

                    images = subject_batch['image'][tio.DATA]
                    clinical_input = subject_batch['data']     # (B, D) with NaNs
                    images, clinical_input = images.to(device), clinical_input.to(device)

                    with self.accelerator.autocast():
                        input_reshaped = clinical_input.unsqueeze(1)  # (B, 1, D)
                        miss_idx = ~clinical_input.isnan()

                        clinical_input = clinical_input.clone()
                        clinical_input[~miss_idx] = 0.0

                        input_reshaped = clinical_input.unsqueeze(1)

                        loss, _, _, nask, _ = self.model(images, input_reshaped, miss_idx, mode=mode)    

                        loss = loss / self.gradient_accumulate_every
                        total_loss += loss.item()
                        total_masked += nask.sum().item()

                    self.accelerator.backward(loss)

                accelerator.clip_grad_norm_(self.model.parameters(), 1.0)
                accelerator.wait_for_everyone()
                self.opt.step()
                self.opt.zero_grad()

                if self.step % self.steps_per_epoch == 0:
                    avg_loss = total_loss / self.steps_per_epoch
                    avg_mask = total_masked / self.steps_per_epoch if self.steps_per_epoch > 0 else 0.0

                    if self.accelerator.is_main_process:
                        self.accelerator.log({
                            "Loss/train_reconstruction": avg_loss,
                            "Mask/NPTs_reconstructed_elements": avg_mask,
                            "learning_rate": self.opt.param_groups[0]["lr"],
                            "step": self.step
                        }, step=self.step)

                        if avg_loss < best_loss:
                            best_loss = avg_loss
                            self.accelerator.print(f"\U0001F3C6 New best loss: {best_loss:.4E}, saving model...")
                            self.save("best")


                    total_loss = 0.0
                    total_masked = 0

                if self.step % self.save_checkpoint_every == 0:
                    self.save(self.step // self.save_checkpoint_every)

                pbar.update(1)

                self.step += 1

        accelerator.print('MAE Pretraining Complete!')


    def run_imputation(self, numeric_columns):

        inference_set = ADDdataset_bio_nan(
            self.train_df,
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

        scaler_path = os.path.join(self.results_folder, "numeric_scaler.pkl")
        scaler = joblib.load(scaler_path)
        self.model.eval()

        all_batches = []

        for i, subject_batch in enumerate(tqdm(inference_dl, desc="Imputing")):
            images = subject_batch['image'][tio.DATA]
            numerics = subject_batch["data"]  # (B, D) with NaN

            images, numerics = images.to(self.accelerator.device), numerics.to(self.accelerator.device)
            miss_idx = ~torch.isnan(numerics)
            filled = numerics.clone()
            filled[~miss_idx] = 0.0

            with torch.no_grad():
                _, pred, _, _, _ = self.model(images, filled.unsqueeze(1), miss_idx, mode='inf')
                pred = pred.squeeze(-1).cpu()

            numerics = numerics.cpu()
            numerics[~miss_idx.cpu()] = pred[~miss_idx.cpu()]
            all_batches.append(numerics)
            self.step += 1

        # Concatenate and inverse transform
        imputed_tensor = torch.cat(all_batches, dim=0)
        imputed_array = scaler.inverse_transform(imputed_tensor.numpy())

        # Save to CSV
        full_df = self.train_df
        imputed_df = full_df.copy()
        imputed_df[numeric_columns] = imputed_array

        save_path = os.path.join('/data/data3/imputed_files', '16.csv')
        imputed_df.to_csv(save_path, index=False)
        print(f"Full imputed CSV saved to {save_path}")

        return imputed_df


    def train_only_clinical(self, mode='train'):
        accelerator = self.accelerator
        device = accelerator.device

        total_loss = 0.0
        total_masked = 0
        best_loss = float('inf') 

        with tqdm(initial=self.step, total=self.train_num_steps, disable=not accelerator.is_main_process) as pbar:
            while self.step <= self.train_num_steps:

                for _ in range(self.gradient_accumulate_every):
                    subject_batch = next(self.train_dl)

                    clinical_input = subject_batch['data']     # (B, D) with NaNs
                    clinical_input = clinical_input.to(device)

                    with self.accelerator.autocast():
                        # MaskedAutoencoder expects (B, 1, D) input and miss_idx mask (B, D)
                        input_reshaped = clinical_input.unsqueeze(1)  # (B, 1, D)
                        miss_idx = ~clinical_input.isnan()

                        clinical_input = clinical_input.clone()
                        clinical_input[~miss_idx] = 0.0

                        # MAE expects (B, 1, D)
                        input_reshaped = clinical_input.unsqueeze(1)

                        loss, _, _, nask = self.model(input_reshaped, miss_idx, mode=mode)

                        loss = loss / self.gradient_accumulate_every
                        total_loss += loss.item()
                        total_masked += nask.sum().item()

                    self.accelerator.backward(loss)

                accelerator.clip_grad_norm_(self.model.parameters(), 1.0)
                accelerator.wait_for_everyone()
                self.opt.step()
                self.opt.zero_grad()

                if self.step % self.steps_per_epoch == 0:
                    avg_loss = total_loss / self.steps_per_epoch
                    avg_mask = total_masked / self.steps_per_epoch if self.steps_per_epoch > 0 else 0.0

                    if self.accelerator.is_main_process:
                        self.accelerator.log({
                            "Loss/train_reconstruction": avg_loss,
                            "Mask/train_reconstructed_elements": avg_mask,
                            "learning_rate": self.opt.param_groups[0]["lr"],
                            "step": self.step
                        }, step=self.step)

                        if avg_loss < best_loss:
                            best_loss = avg_loss
                            self.accelerator.print(f"\U0001F3C6 New best loss: {best_loss:.4E}, saving model...")
                            self.save("best")

                    total_loss = 0.0
                    total_masked = 0

                if self.step % self.save_checkpoint_every == 0:
                    self.save(self.step // self.save_checkpoint_every)

                pbar.set_description(f'Recon Loss: {total_loss:.4E}')
                pbar.update(1)

                self.step += 1

        accelerator.print('MAE Pretraining Complete!')


    def run_imputation_only_clinical(self, numeric_columns):

        inference_set = ADDdataset_bio_nan(
            self.train_df,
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

        scaler_path = os.path.join(self.results_folder, "numeric_scaler.pkl")
        scaler = joblib.load(scaler_path)
        self.model.eval()

        all_batches = []

        for i, subject_batch in enumerate(tqdm(inference_dl, desc="Imputing")):
            numerics = subject_batch["data"]  # (B, D) with NaN

            numerics = numerics.to(self.accelerator.device)
            miss_idx = ~torch.isnan(numerics)
            filled = numerics.clone()
            filled[~miss_idx] = 0.0

            with torch.no_grad():
                _, pred, _, _ = self.model(filled.unsqueeze(1), miss_idx, mode='inf')
                pred = pred.squeeze(-1).cpu()

            numerics = numerics.cpu()
            numerics[~miss_idx.cpu()] = pred[~miss_idx.cpu()]
            all_batches.append(numerics)
            self.step += 1

        # Concatenate and inverse transform
        imputed_tensor = torch.cat(all_batches, dim=0)
        imputed_array = scaler.inverse_transform(imputed_tensor.numpy())

        # Save to CSV
        full_df = self.train_df
        imputed_df = full_df.copy()
        imputed_df[numeric_columns] = imputed_array

        save_path = os.path.join('/data/data3/imputed_files', '16-r.csv')
        imputed_df.to_csv(save_path, index=False)
        print(f"✅ Full imputed CSV saved to {save_path}")

        return imputed_df
