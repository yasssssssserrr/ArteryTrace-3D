from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
import torch.nn.functional as F
from monai.inferers import sliding_window_inference

from .config import Config
from .data import coordinate_channels, load_manifest
from .geometry import load_volume, save_native_mask
from .model import CoordMedNeXt
from .train import load_checkpoint


@torch.inference_mode()
def predict_volume(
    model: torch.nn.Module, image: np.ndarray, config: Config, device: torch.device
) -> np.ndarray:
    # Pad only at the high end, with the same rule used by training crops.
    shape = image.shape
    padding = [max(0, patch - real) for patch, real in zip(config.patch_size, shape)]
    volume = torch.from_numpy(image)[None, None]
    if any(padding):
        volume = F.pad(
            volume,
            tuple(value for amount in reversed(padding) for value in (0, amount)),
        )
    use_amp = config.amp and device.type == "cuda"

    def predict_window(window: torch.Tensor, locations: list) -> torch.Tensor:
        if config.coordinates:
            starts = [
                tuple(axis.start for axis in location[2:]) for location in locations
            ]
            window = coordinate_channels(window, shape, starts)
        with torch.autocast(device.type, enabled=use_amp):
            return model(window).float()

    logits = sliding_window_inference(
        volume,
        config.patch_size,
        1,
        predict_window,
        overlap=config.overlap,
        mode="gaussian",
        sw_device=device,
        device="cpu",
        with_coord=True,
    )[0]
    mask = np.empty(shape, dtype=np.uint8)
    for start in range(0, shape[0], 8):
        end = min(start + 8, shape[0])
        mask[start:end] = (
            logits[:, start:end, : shape[1], : shape[2]]
            .argmax(0)
            .to(torch.uint8)
            .numpy()
        )
    return mask


def predict_fold(
    cache: Path, checkpoint: Path, output: Path, device: torch.device
) -> None:
    if output.exists():
        raise FileExistsError(
            f"Prediction output already exists: {output}. Choose a new directory."
        )
    manifest, manifest_hash = load_manifest(cache)
    state = load_checkpoint(checkpoint, manifest_hash)
    config = Config(**state["config"])
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    model = CoordMedNeXt(config).to(device)
    model.load_state_dict(state["model"])
    model.eval()
    root = Path(manifest["dataset_root"])
    validation = [case for case in manifest["cases"] if case["split"] == "validation"]
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="ta36-predict-", dir=output.parent) as temporary:
        staged = Path(temporary) / "predictions"
        staged.mkdir()
        for index, case in enumerate(validation, 1):
            native = load_volume(root / case["image"])
            image = np.load(cache / case["id"] / "image.npy", allow_pickle=False)
            mask = predict_volume(model, image, config, device)
            output_path = staged / f"{case['id']}.nii.gz"
            save_native_mask(
                mask, np.asarray(case["working_affine"]), native, output_path
            )
            print(f"Predicted {index}/{len(validation)} {output_path.name}", flush=True)
        staged.rename(output)
