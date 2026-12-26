"""Collect the four models in the layout that inference.py expects, without optimizer states."""

import argparse
import shutil
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
UZH = {"uzh-resencm": "resEncM_*", "uzh-plainconv": "plain_conv_*", "uzh-primus": "primusV3S_*"}


def copy_model(source, fold, target):
    # These are our own and UZH's published nnU-Net files. They hold NumPy objects next to the weights.
    checkpoint = torch.load(source / fold / "checkpoint_final.pth", map_location="cpu", weights_only=False)
    target.mkdir(parents=True, exist_ok=True)
    torch.save({"network_weights": checkpoint["network_weights"],
                "configuration": checkpoint["init_args"]["configuration"]}, target / "checkpoint.pth")
    for name in ("plans.json", "dataset.json"):
        shutil.copy2(source / name, target / name)
    print(f"{target.name}: {(target / 'checkpoint.pth').stat().st_size / 1e6:.0f} MB")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tb56", type=Path, help="Trained nnU-Net model folder with fold_0/checkpoint_final.pth")
    parser.add_argument("--uzh", type=Path, default=ROOT / "data/pretrained/uzh_ta36")
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "model/arterytrace-tb56")
    args = parser.parse_args()
    for name, pattern in UZH.items():
        folders = list(args.uzh.glob(pattern))
        if len(folders) != 1:
            raise FileNotFoundError(f"Expected one {pattern} folder in {args.uzh}, found {len(folders)}")
        copy_model(folders[0], "fold_4", args.output / name)
    copy_model(args.tb56, "fold_0", args.output / "tb56")


if __name__ == "__main__":
    main()
