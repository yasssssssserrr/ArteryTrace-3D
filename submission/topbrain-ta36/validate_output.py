"""Check a TopBrain output mask against its local test input."""

import argparse
import os
from pathlib import Path

import numpy as np
import SimpleITK as sitk


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-file", type=Path, required=True)
    args = parser.parse_args()

    inputs = sorted(
        path
        for pattern in ("*.mha", "*.nii", "*.nii.gz")
        for path in args.input_dir.glob(pattern)
    )
    if len(inputs) != 1:
        raise SystemExit(f"Expected one input image, found {len(inputs)}")
    if not args.output_file.is_file():
        raise SystemExit(f"Output mask is missing: {args.output_file}")

    image = sitk.ReadImage(str(inputs[0]))
    mask = sitk.ReadImage(str(args.output_file))
    checks = {
        "size": image.GetSize() == mask.GetSize(),
        "spacing": np.allclose(image.GetSpacing(), mask.GetSpacing(), atol=1e-5),
        "origin": np.allclose(image.GetOrigin(), mask.GetOrigin(), atol=1e-5),
        "direction": np.allclose(image.GetDirection(), mask.GetDirection(), atol=1e-5),
    }
    labels = sitk.GetArrayViewFromImage(mask)
    max_label = 56 if os.environ.get("TOPBRAIN_TRACK", "ta36").lower() == "tb56" else 36
    checks[f"Labels 0..{max_label}"] = (
        labels.size > 0 and labels.min() >= 0 and labels.max() <= max_label
    )
    for name, passed in checks.items():
        print(f"{name}: {'OK' if passed else 'FAILED'}")
    if not all(checks.values()):
        raise SystemExit("Output validation failed")


if __name__ == "__main__":
    main()
