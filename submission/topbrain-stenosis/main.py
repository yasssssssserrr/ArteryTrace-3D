"""Container entry point: segment the vessels with the TB56 models, then grade the 24 vessels of interest."""

import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import SimpleITK as sitk
from sklearn.exceptions import InconsistentVersionWarning

from arterytrace.stenosis import grade, measure, report

INPUT, OUTPUT = Path("/input"), Path("/output")
SOCKETS = {"head-ct-angiography": ("CTA", "head-ct-angio"), "head-mr-angiography": ("MRA", "head-mr-angio")}
SEGMENTATION_NAMES = {"CTA": "ct", "MRA": "mr"}


def load_model(path):
    with warnings.catch_warnings():
        # A model from another scikit-learn version could grade differently without failing.
        warnings.simplefilter("error", InconsistentVersionWarning)
        return joblib.load(path)


def detect(labels, spacing, modality, model):
    """`labels` has LPS+ axes in x, y, z order."""
    vessels = measure(labels, spacing, modality)
    return report(vessels, grade(vessels, modality, model))


def read_scan(folder):
    files = [path for path in sorted(folder.iterdir()) if path.name.endswith((".mha", ".nii.gz", ".nii"))]
    if len(files) != 1:
        raise ValueError(f"Expected one scan in {folder}, found {len(files)}")
    # The challenge gives stenosis locations as voxel indices along LPS+ axes.
    return sitk.DICOMOrient(sitk.ReadImage(str(files[0])), "LPS")


def main():
    from inference import infer  # Loads PyTorch

    model = load_model(Path(__file__).with_name("stenosis.joblib"))
    (socket,) = [entry["socket"]["slug"] for entry in json.loads((INPUT / "inputs.json").read_text())]
    modality, folder = SOCKETS[socket]
    scan = read_scan(INPUT / "images" / folder)
    mask = infer(scan, SEGMENTATION_NAMES[modality])
    result = detect(sitk.GetArrayFromImage(mask).transpose(2, 1, 0).astype(np.uint8), scan.GetSpacing(), modality, model)
    (OUTPUT / "head-vessel-stenosis-detection.json").write_text(json.dumps(result, indent=4))
    print(f"{len(result['stenoses'])} findings, {len(result['missing'])} missing vessels")


if __name__ == "__main__":
    main()
