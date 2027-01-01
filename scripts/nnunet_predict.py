"""Predict one prepared scan inside the nnU-Net environment. Started by infer_scan.py."""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "submission/topbrain-tb56"))
from fusion import most_likely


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
    plans, configuration = predictor.plans_manager, predictor.configuration_manager
    data, _, properties = configuration.preprocessor_class(verbose=False).run_case(
        [args.i], None, plans, configuration, predictor.dataset_json)
    logits = predictor.predict_logits_from_preprocessed_data(torch.from_numpy(np.asarray(data)))
    # nnU-Net's own export enlarges all 57 class scores at once, which needs over 30 GB for a typical MRA scan.
    labels = np.zeros(properties["shape_before_cropping"], dtype=np.uint8)
    box = tuple(slice(start, stop) for start, stop in properties["bbox_used_for_cropping"])
    labels[box] = most_likely(logits, properties["shape_after_cropping_and_before_resampling"])
    plans.image_reader_writer_class().write_seg(
        labels.transpose(plans.transpose_backward), f"{args.o}.nii.gz", properties)


if __name__ == "__main__":
    main()
