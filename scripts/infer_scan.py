"""Run a released or locally trained ArteryTrace-3D ResEnc M model on one CTA or MRA scan."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import torch

from coordmednext_ta36.geometry import mask_absent_vessels

ROOT = Path(__file__).resolve().parents[1]
HF_REPO_ID = "Lopinx2/arterytrace-3d-resencm-ta36"
DEFAULT_MODEL_DIR = ROOT / "model-release" / "arterytrace-3d-resencm-ta36"
# nnU-Net deletes checkpoint_latest.pth when training finishes. The TA36 release only has that one.
CHECKPOINTS = ("checkpoint_final.pth", "checkpoint_latest.pth")
RELEASE_FILES = ("dataset.json", "plans.json", "fold_0/checkpoint_latest.pth")


def default_output_path(input_path: Path) -> Path:
    name = input_path.name
    if name.lower().endswith(".nii.gz"):
        return input_path.with_name(f"{name[:-7]}_arteries.nii.gz")
    ext = input_path.suffix or ".nii.gz"
    return input_path.with_name(f"{input_path.stem}_arteries{ext}")


def find_tool(name: str) -> str:
    on_path = shutil.which(name)
    if on_path:
        return on_path
    local = ROOT / ".venv-nnunet" / ("Scripts" if os.name == "nt" else "bin") / name
    if os.name == "nt":
        local = local.with_name(f"{name}.exe")
    if local.is_file():
        return str(local)
    raise FileNotFoundError(f"{name} not found on PATH or in .venv-nnunet. Install nnunetv2==2.8.1 (see README.md).")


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


def find_checkpoint(model_dir: Path) -> str | None:
    if not all((model_dir / name).is_file() for name in ("dataset.json", "plans.json")):
        return None
    return next((name for name in CHECKPOINTS if (model_dir / "fold_0" / name).is_file()), None)


def ensure_model(model_dir: Path) -> Path:
    if find_checkpoint(model_dir):
        return model_dir
    if model_dir.resolve() != DEFAULT_MODEL_DIR.resolve():
        raise FileNotFoundError(
            f"No complete model in {model_dir}. Expected dataset.json, plans.json and "
            f"fold_0/{' or fold_0/'.join(CHECKPOINTS)}"
        )

    # The hf tool is installed with nnU-Net's own dependencies.
    subprocess.run([find_tool("hf"), "download", HF_REPO_ID, *RELEASE_FILES, "--local-dir", str(model_dir)],
                   check=True)
    if not find_checkpoint(model_dir):
        raise FileNotFoundError(f"Incomplete model folder at {model_dir}; expected {RELEASE_FILES}")
    return model_dir


def infer_scan(
    input_path: Path,
    output_path: Path | None = None,
    model_dir: Path = DEFAULT_MODEL_DIR,
    device: str = "auto",
    max_label: int = 36,
    modality: str | None = None,
) -> Path:
    if max_label > 36 and modality is None:
        raise ValueError("TB56 needs the modality (ct or mr) to remove classes it never labels")
    if not input_path.is_file():
        raise FileNotFoundError(f"Input scan not found: {input_path}")

    img = sitk.ReadImage(str(input_path))
    if img.GetDimension() != 3:
        raise ValueError(f"Expected a 3D scan, got {img.GetDimension()}D image: {input_path}")

    resolved_model = ensure_model(model_dir)
    checkpoint = find_checkpoint(resolved_model)
    predict_cmd = find_tool("nnUNetv2_predict_from_modelfolder")
    resolved_device = select_device(device)
    target = output_path or default_output_path(input_path)

    # The models learned from LPS scans, and SimpleITKIO does not reorient its input.
    orientation = sitk.DICOMOrientImageFilter.GetOrientationFromDirectionCosines(img.GetDirection())
    lps = sitk.DICOMOrient(img, "LPS")

    with tempfile.TemporaryDirectory(prefix="arterytrace-") as tmp:
        work = Path(tmp)
        in_dir = work / "input"
        out_dir = work / "output"
        in_dir.mkdir()
        out_dir.mkdir()

        staged = in_dir / "case_0000.nii.gz"
        if orientation == "LPS" and input_path.name.lower().endswith(".nii.gz"):
            shutil.copy2(input_path, staged)
        else:
            sitk.WriteImage(lps, str(staged))

        command = [
            predict_cmd,
            "-i", str(in_dir),
            "-o", str(out_dir),
            "-m", str(resolved_model),
            "-f", "0",
            "-chk", checkpoint,
            "--disable_tta",
            "-npp", "1",
            "-nps", "1",
            "-device", resolved_device,
        ]
        # Checkpoints from the project's own trainers name a class that nnU-Net has to find.
        os.environ.setdefault("nnUNet_extTrainer", str(Path(__file__).parent / "nnunet_trainers"))
        subprocess.run(command, check=True)

        pred_path = out_dir / "case.nii.gz"
        if not pred_path.is_file():
            raise RuntimeError(f"nnU-Net did not write {pred_path}")

        pred_img = sitk.DICOMOrient(sitk.ReadImage(str(pred_path)), orientation)
        labels = sitk.GetArrayFromImage(pred_img)
        expected_shape = tuple(reversed(img.GetSize()))
        if labels.shape != expected_shape:
            raise RuntimeError(f"Prediction shape {labels.shape} does not match input {expected_shape}")
        if labels.min() < 0 or labels.max() > max_label:
            raise RuntimeError(
                f"Predicted labels must be in 0..{max_label}, got {labels.min()}..{labels.max()}"
            )

        if modality is not None:
            labels = mask_absent_vessels(labels, modality)
        result = sitk.GetImageFromArray(labels.astype(np.uint8, copy=False))
        result.CopyInformation(img)
        target.parent.mkdir(parents=True, exist_ok=True)
        sitk.WriteImage(result, str(target))
        return target


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Segment one CTA or MRA scan with the released TA36 model or a local TB56 model."
    )
    parser.add_argument("input", type=Path, help="Input 3D scan (.nii.gz, .nii, .mha, etc.)")
    parser.add_argument("-o", "--output", type=Path, help="Output mask path (defaults to <input>_arteries.<ext>)")
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=DEFAULT_MODEL_DIR,
        help=f"Local model folder. Only the default folder downloads {HF_REPO_ID}",
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--track", choices=("ta36", "tb56"), default="ta36")
    parser.add_argument("--modality", choices=("ct", "mr"), help="Scan type, required for tb56")
    args = parser.parse_args(argv)
    if args.track == "tb56" and (args.modality is None or args.model_dir == DEFAULT_MODEL_DIR):
        parser.error("tb56 needs --modality and --model-dir with a trained TB56 model")
    out = infer_scan(
        args.input,
        args.output,
        args.model_dir,
        args.device,
        max_label=56 if args.track == "tb56" else 36,
        modality=args.modality,
    )
    print(f"Saved artery mask to {out}")


if __name__ == "__main__":
    main()
