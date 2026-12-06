"""Build the inference-only release for the evaluated ResEnc M checkpoint."""

import hashlib
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

ROOT = Path(__file__).resolve().parents[1]
MODEL = (
    ROOT / "runs/resenc-m-fold0/results/Dataset036_TA36Fold0"
    / "nnUNetTrainerNoMirroring__nnUNetResEncUNetMPlans__3d_fullres"
)
RELEASE = ROOT / "model-release/arterytrace-3d-resencm-ta36"
SOURCE_SHA256 = "0cb451917309c8a3f3e0296a471c8632ee794abec43ea0c256495a34abb40e13"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    source = MODEL / "fold_0/checkpoint_latest.pth"
    if RELEASE.exists():
        raise FileExistsError(f"Release folder already exists: {RELEASE}")
    if sha256(source) != SOURCE_SHA256:
        raise ValueError("The training checkpoint differs from the evaluated epoch 549 save")
    # This trusted local training checkpoint contains objects used for resuming training.
    checkpoint = torch.load(source, map_location="cpu", weights_only=False)
    dataset = json.loads((MODEL / "dataset.json").read_bytes())
    RELEASE.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=RELEASE.parent) as temp:
        stage = Path(temp) / RELEASE.name
        fold = stage / "fold_0"
        fold.mkdir(parents=True)
        weight_path = fold / source.name
        torch.save({
            "network_weights": checkpoint["network_weights"],
            "trainer_name": checkpoint["trainer_name"],
            "init_args": {"configuration": checkpoint["init_args"]["configuration"]},
            "inference_allowed_mirroring_axes": checkpoint["inference_allowed_mirroring_axes"],
        }, weight_path)
        keys = ("channel_names", "labels", "file_ending", "overwrite_image_reader_writer")
        (stage / "dataset.json").write_text(
            json.dumps({key: dataset[key] for key in keys}, indent=2) + "\n", encoding="utf-8"
        )
        shutil.copyfile(MODEL / "plans.json", stage / "plans.json")
        shutil.copyfile(ROOT / "docs/huggingface-model-card.md", stage / "README.md")
        shutil.copyfile(
            ROOT / "docs/results/resenc-m-epoch-549.json", stage / "evaluation-summary.json"
        )
        (stage / "release.json").write_text(json.dumps({
            "nnunetv2": "2.8.1",
            "log_epoch": 549,
            "completed_epochs": 550,
            "source_checkpoint_sha256": SOURCE_SHA256,
            "sha256": {file.relative_to(stage).as_posix(): sha256(file)
                       for file in sorted(stage.rglob("*")) if file.is_file()},
        }, indent=2) + "\n", encoding="utf-8")
        stage.rename(RELEASE)
    print(f"Upload folder: {RELEASE}")


if __name__ == "__main__":
    main()
