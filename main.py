import yaml
import argparse
from train import Trainer

def load_config(config_path="/jhbak/add/config/config.yaml"):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-m", "--mode", type=str, default="train", choices=["train", "inference"])
    parser.add_argument("-c", "--checkpoint", type=str, default=None)
    args = parser.parse_args()

    config = load_config()
    
    if args.mode == 'inference':
        assert args.checkpoint is not None
        trainer = Trainer(config, mode='inference')
    else:
        trainer = Trainer(config)
    
    if args.checkpoint:
        trainer.load(args.checkpoint)

    if args.mode == "train":
        trainer.train()
    else:
        trainer.inference()
