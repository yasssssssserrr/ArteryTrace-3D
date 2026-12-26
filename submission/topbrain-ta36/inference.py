"""Inference adapter for the TopBrain TA36 Grand Challenge interface."""

import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import torch


do_you_use_pytorch_cuda = True

MODEL_DIR = Path(
    os.environ.get("MODEL_DIR", "/opt/ml/model")
) / "arterytrace-3d-resencm-ta36"


def _select_device() -> str:
    requested = os.environ.get("TA36_INFERENCE_DEVICE", "auto").lower()
    if requested not in {"auto", "cpu", "cuda"}:
        raise ValueError("TA36_INFERENCE_DEVICE must be auto, cpu, or cuda")
    if requested == "cpu":
        return "cpu"
    if not torch.cuda.is_available():
        if requested == "cuda":
            raise RuntimeError("CUDA was requested but is unavailable")
        return "cpu"

    major, minor = torch.cuda.get_device_capability()
    architecture = f"sm_{major}{minor}"
    if architecture in torch.cuda.get_arch_list():
        return "cuda"
    if requested == "cuda":
        raise RuntimeError(
            f"PyTorch does not support this GPU architecture ({architecture})"
        )
    print(f"GPU architecture {architecture} is unsupported by this PyTorch build; using CPU")
    return "cpu"


def _infer(img: sitk.Image) -> sitk.Image:
    if not MODEL_DIR.is_dir():
        raise FileNotFoundError(
            f"Model files not found in {MODEL_DIR}. Upload the model tarball "
            "with an arterytrace-3d-resencm-ta36/ top-level directory."
        )

    with tempfile.TemporaryDirectory(prefix="ta36-") as temporary_dir:
        work_dir = Path(temporary_dir)
        input_dir = work_dir / "input"
        output_dir = work_dir / "output"
        input_dir.mkdir()
        output_dir.mkdir()

        sitk.WriteImage(img, str(input_dir / "case_0000.nii.gz"))
        command = [
            "nnUNetv2_predict_from_modelfolder",
            "-i",
            str(input_dir),
            "-o",
            str(output_dir),
            "-m",
            str(MODEL_DIR),
            "-f",
            "0",
            "-chk",
            "checkpoint_latest.pth",
            "--disable_tta",
            "--disable_progress_bar",
            "-npp",
            "1",
            "-nps",
            "1",
            "-device",
            _select_device(),
        ]
        subprocess.run(command, check=True)

        prediction_path = output_dir / "case.nii.gz"
        if not prediction_path.is_file():
            raise RuntimeError(f"nnU-Net did not create {prediction_path}")

        prediction = sitk.ReadImage(str(prediction_path))
        labels = sitk.GetArrayFromImage(prediction)
        input_shape = tuple(reversed(img.GetSize()))
        if labels.shape != input_shape:
            raise RuntimeError(
                f"Prediction shape {labels.shape} does not match input "
                f"{input_shape}"
            )
        max_label = 56 if os.environ.get("TOPBRAIN_TRACK", "ta36").lower() == "tb56" else 36
        if labels.min() < 0 or labels.max() > max_label:
            raise RuntimeError(
                f"Predicted labels must be in 0..{max_label}, got "
                f"{labels.min()}..{labels.max()}"
            )

        result = sitk.GetImageFromArray(labels.astype(np.uint8, copy=False))
        result.CopyInformation(img)
        return result


def infer_ct(img: sitk.Image) -> sitk.Image:
    """Segment one CTA volume into TA36 labels."""
    return _infer(img)


def infer_mr(img: sitk.Image) -> sitk.Image:
    """Segment one MRA volume into TA36 labels."""
    return _infer(img)
