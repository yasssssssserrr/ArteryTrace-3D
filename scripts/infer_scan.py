"""Run a trained TB56 ResEnc M model on one CTA or MRA scan."""

from __future__ import annotations

import argparse
import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import torch

from arterytrace.geometry import NUM_CLASSES, mask_absent_vessels

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = "checkpoint_final.pth"
MASK_ENDINGS = (".nii.gz", ".nii", ".mha", ".mhd", ".nrrd", ".nhdr", ".hdr", ".img")
MODEL_FILES = ("dataset.json", "plans.json", f"fold_0/{CHECKPOINT}")


def default_output_path(input_path: Path) -> Path:
    name = input_path.name
    if name.lower().endswith(".nii.gz"):
        return input_path.with_name(f"{name[:-7]}_vessels.nii.gz")
    ext = input_path.suffix or ".nii.gz"
    return input_path.with_name(f"{input_path.stem}_vessels{ext}")


def nnunet_python() -> str:
    if importlib.util.find_spec("nnunetv2"):
        return sys.executable
    local = ROOT / ".venv-nnunet" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if local.is_file():
        return str(local)
    raise FileNotFoundError("nnU-Net not found here or in .venv-nnunet. Install nnunetv2==2.8.1 (see README.md).")


def select_device(requested: str) -> str:
    if requested == "cpu":
        return "cpu"
    if not torch.cuda.is_available():
        if requested == "cuda":
            raise RuntimeError("CUDA was requested but is unavailable")
        return "cpu"

    major, minor = torch.cuda.get_device_capability()
    arch = f"sm_{major}{minor}"
    if arch in torch.cuda.get_arch_list():
        return "cuda"
    if requested == "cuda":
        raise RuntimeError(f"PyTorch does not support GPU architecture {arch}")
    print(f"GPU architecture {arch} is unsupported by this PyTorch build; using CPU")
    return "cpu"


def require_model(model_dir: Path) -> None:
    missing = [name for name in MODEL_FILES if not (model_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"No complete model in {model_dir}. Missing {', '.join(missing)}")


def infer_scan(
    input_path: Path,
    model_dir: Path,
    modality: str,
    output_path: Path | None = None,
    device: str = "auto",
) -> Path:
    if not input_path.is_file():
        raise FileNotFoundError(f"Input scan not found: {input_path}")

    # Checked first, because prediction takes minutes.
    target = output_path or default_output_path(input_path)
    if not target.name.lower().endswith(MASK_ENDINGS):
        raise ValueError(f"Cannot write a mask to {target}. Use one of these endings: {', '.join(MASK_ENDINGS)}")
    if target.exists() and target.samefile(input_path):
        raise ValueError(f"The output would replace the input scan: {input_path}")

    img = sitk.ReadImage(str(input_path))
    if img.GetDimension() != 3:
        raise ValueError(f"Expected a 3D scan, got {img.GetDimension()}D image: {input_path}")

    require_model(model_dir)
    python = nnunet_python()
    resolved_device = select_device(device)

    # The models learned from LPS scans, and SimpleITKIO does not reorient its input.
    orientation = sitk.DICOMOrientImageFilter.GetOrientationFromDirectionCosines(img.GetDirection())
    lps = sitk.DICOMOrient(img, "LPS")

    with tempfile.TemporaryDirectory(prefix="arterytrace-") as tmp:
        work = Path(tmp)
        staged = work / "case_0000.nii.gz"
        pred_path = work / "case.nii.gz"
        if orientation == "LPS" and input_path.name.lower().endswith(".nii.gz"):
            shutil.copy2(input_path, staged)
        else:
            sitk.WriteImage(lps, str(staged))

        command = [
            python, str(Path(__file__).with_name("nnunet_predict.py")),
            "-i", str(staged),
            "-o", str(pred_path.with_name("case")),
            "-m", str(model_dir),
            "-chk", CHECKPOINT,
            "-device", resolved_device,
        ]
        # Checkpoints from the project's own trainers name a class that nnU-Net has to find.
        os.environ.setdefault("nnUNet_extTrainer", str(Path(__file__).parent / "nnunet_trainers"))
        subprocess.run(command, check=True)

        if not pred_path.is_file():
            raise RuntimeError(f"nnU-Net did not write {pred_path}")

        pred_img = sitk.DICOMOrient(sitk.ReadImage(str(pred_path)), orientation)
        labels = sitk.GetArrayFromImage(pred_img)
        expected_shape = tuple(reversed(img.GetSize()))
        if labels.shape != expected_shape:
            raise RuntimeError(f"Prediction shape {labels.shape} does not match input {expected_shape}")
        if labels.min() < 0 or labels.max() >= NUM_CLASSES:
            raise RuntimeError(
                f"Predicted labels must be in 0..{NUM_CLASSES - 1}, got {labels.min()}..{labels.max()}"
            )

        labels = mask_absent_vessels(labels, modality)
        result = sitk.GetImageFromArray(labels.astype(np.uint8, copy=False))
        result.CopyInformation(img)
        target.parent.mkdir(parents=True, exist_ok=True)
        sitk.WriteImage(result, str(target))
        return target


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Input 3D scan (.nii.gz, .nii, .mha, etc.)")
    parser.add_argument("--model-dir", type=Path, required=True, help="nnU-Net model folder that contains fold_0")
    parser.add_argument("--modality", choices=("ct", "mr"), required=True, help="Scan type")
    parser.add_argument("-o", "--output", type=Path, help="Output mask path (defaults to <input>_vessels.<ext>)")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args(argv)
    out = infer_scan(args.input, args.model_dir, args.modality, args.output, args.device)
    print(f"Saved vessel mask to {out}")


if __name__ == "__main__":
    main()
