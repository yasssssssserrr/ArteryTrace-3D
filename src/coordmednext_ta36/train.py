import os
import platform
import sys
from dataclasses import asdict
from pathlib import Path

import monai
import numpy as np
import torch
from monai.losses import DiceLoss

from .config import Config
from .data import load_manifest, sample_patch, write_json
from .model import CoordMedNeXt


def get_device(name: str) -> torch.device:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested but is unavailable in this PyTorch installation"
        )
    return torch.device(name)


def load_checkpoint(path: Path, manifest_hash: str) -> dict:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["manifest_sha256"] != manifest_hash:
        raise ValueError(
            f"Checkpoint {path} belongs to a different prepared dataset or fold"
        )
    return checkpoint


def segmentation_loss(
    dice: DiceLoss,
    logits: torch.Tensor,
    target: torch.Tensor,
    *,
    class_balanced: bool = False,
) -> torch.Tensor:
    # Gathering the true-class log probability avoids CUDA's non-deterministic N-D NLL kernel.
    log_probabilities = logits.float().log_softmax(dim=1)
    negative_log_likelihood = -log_probabilities.gather(1, target)
    dice_error = dice(log_probabilities.exp(), target)
    if not class_balanced:
        return dice_error + negative_log_likelihood.mean()

    counts = target.flatten().bincount(minlength=logits.shape[1])
    present = counts[1:] > 0
    foreground_classes = present.sum().clamp_min(1)
    # Give background and foreground equal total weight when both are present.
    weights = counts.clamp_min(1).float().reciprocal()
    weights[1:] /= foreground_classes
    groups = ((counts[0] > 0).int() + present.any().int()).clamp_min(1)
    cross_entropy = (negative_log_likelihood * weights[target]).sum() / groups
    foreground_dice_error = (dice_error.flatten() * present).sum() / foreground_classes
    return foreground_dice_error + cross_entropy


def train(
    cache: Path, run: Path, config: Config, device: torch.device, resume: bool
) -> Path:
    manifest, manifest_hash = load_manifest(cache)
    if (manifest["seed"], manifest["spacing_mm"]) != (
        config.seed,
        list(config.spacing_mm),
    ):
        raise ValueError("Config seed or spacing differs from the prepared manifest")
    training = [case for case in manifest["cases"] if case["split"] == "train"]
    run.mkdir(parents=True, exist_ok=True)
    last_path = run / "last.pt"
    if last_path.exists() != resume:
        raise ValueError(
            "Use --resume with an existing last.pt, or a new run directory to start fresh"
        )

    torch.manual_seed(config.seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    model = CoordMedNeXt(config).to(device)
    dice = DiceLoss(
        include_background=False,
        to_onehot_y=True,
        batch=config.class_balanced_loss,
        reduction="none" if config.class_balanced_loss else "mean",
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config.epochs
    )
    use_amp = config.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    history = []
    if resume:
        state = load_checkpoint(last_path, manifest_hash)
        if Config(**state["config"]) != config or state["device_type"] != device.type:
            raise ValueError(
                "Resume requires the original configuration and device type"
            )
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        history = state["history"]
    else:
        write_json(
            run / "run.json",
            {
                "config": asdict(config),
                "manifest_sha256": manifest_hash,
                "python": sys.version,
                "platform": platform.platform(),
                "torch": str(torch.__version__),
                "monai": monai.__version__,
                "cuda": torch.version.cuda,
                "device": torch.cuda.get_device_name(device)
                if device.type == "cuda"
                else "cpu",
            },
        )

    model.train()
    for epoch in range(len(history), config.epochs):
        rng = np.random.default_rng([config.seed, epoch])
        torch.manual_seed(config.seed + epoch)
        loss_sum = torch.zeros((), device=device)
        for step in range(config.steps_per_epoch):
            index = step % len(training)
            if index == 0:
                case_order = rng.permutation(len(training))
            case = training[case_order[index]]
            x, y = sample_patch(cache, case, config, rng)
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=use_amp):
                logits = model(x)
            loss = segmentation_loss(
                dice, logits, y, class_balanced=config.class_balanced_loss
            )
            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"Non-finite training loss at epoch {epoch + 1}, step {step + 1}"
                )
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_sum += loss.detach()

        history.append(
            {
                "epoch": epoch + 1,
                "mean_loss": loss_sum.item() / config.steps_per_epoch,
                "learning_rate": optimizer.param_groups[0]["lr"],
            }
        )
        scheduler.step()
        temporary = last_path.with_suffix(".tmp")
        torch.save(
            {
                "config": asdict(config),
                "manifest_sha256": manifest_hash,
                "device_type": device.type,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(),
                "history": history,
            },
            temporary,
        )
        temporary.replace(last_path)
        print(
            f"Epoch {epoch + 1}/{config.epochs} loss={history[-1]['mean_loss']:.5f}",
            flush=True,
        )
    return last_path
