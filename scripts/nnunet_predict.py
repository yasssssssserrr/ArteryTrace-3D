"""Predict one prepared scan inside the nnU-Net environment. Started by infer_scan.py."""

import argparse

import torch
from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-i", required=True, help="Scan in LPS orientation")
    parser.add_argument("-o", required=True, help="Output mask path without .nii.gz")
    parser.add_argument("-m", required=True, help="nnU-Net model folder")
    parser.add_argument("-chk", required=True, help="Checkpoint name in fold_0")
    parser.add_argument("-device", choices=("cpu", "cuda"), required=True)
    args = parser.parse_args()

    device = torch.device(args.device)
    predictor = nnUNetPredictor(use_mirroring=False, device=device,
                                perform_everything_on_device=device.type == "cuda")
    predictor.initialize_from_trained_model_folder(args.m, (0,), args.chk)
    # nnU-Net's own command sends the 57-class scores to a second process, which fails on Windows above 2 GB.
    predictor.predict_from_files_sequential([[args.i]], [args.o])


if __name__ == "__main__":
    main()
