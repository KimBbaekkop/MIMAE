import yaml
import argparse
from train_imputation import Trainer
import os
import random
import numpy as np
import torch

def load_config(config_path=""):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-m", "--mode", type=str, default="train", choices=["train", "inf"])
    parser.add_argument("-c", "--checkpoint", type=str, default=None)
    parser.add_argument("-d", "--config", type=str, default="MIMAE", choices=["MIMAE", "ReMasker"])
    args = parser.parse_args()

    config = load_config(f'./config/{args.config}.yaml')
    set_seed(config['experiment']['seed'])
    if args.mode != 'train':
        assert args.checkpoint is not None
        trainer = Trainer(config, mode='inference')
    else:
        trainer = Trainer(config)
    
    if args.checkpoint:
        trainer.load(args.checkpoint)

    if args.mode == "train":
        if args.config == 'MIMAE':
            trainer.train(mode=args.mode)
        if args.config == 'ReMasker':
            trainer.train_only_clinical(mode=args.mode)
    if args.mode == 'inf':
        if args.config == 'MIMAE':
            trainer.run_imputation(numeric_columns=[
                'CDRSB', 'ADAS11', 'ADAS13', 'ADASQ4',
                'MMSE', 'RAVLT_immediate', 'RAVLT_learning', 'RAVLT_forgetting', 
                'RAVLT_perc_forgetting', 
                'LDELTOTAL',
                'DIGITSCOR', 
                'TRABSCOR', 'FAQ', 
                'MOCA', 
                'mPACCdigit', 'mPACCtrailsB'
            ])
        if args.config == 'ReMasker':
            trainer.run_imputation_only_clinical(numeric_columns=[
                'CDRSB', 'ADAS11', 'ADAS13', 'ADASQ4',
                'MMSE', 'RAVLT_immediate', 'RAVLT_learning', 'RAVLT_forgetting', 
                'RAVLT_perc_forgetting', 
                'LDELTOTAL', 
                'DIGITSCOR', 
                'TRABSCOR', 'FAQ', 
                'MOCA', 
                'mPACCdigit', 'mPACCtrailsB'
            ])
