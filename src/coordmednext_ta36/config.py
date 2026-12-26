import json
from dataclasses import dataclass
from pathlib import Path

NUM_CLASSES = 37
FOLD = 0
NUM_FOLDS = 5


@dataclass(frozen=True)
class Config:
    seed: int
    spacing_mm: tuple[float, float, float]
    patch_size: tuple[int, int, int]
    base_channels: int
    kernel_size: int
    coordinates: bool
    foreground_probability: float
    epochs: int
    steps_per_epoch: int
    learning_rate: float
    weight_decay: float
    overlap: float
    amp: bool
    class_balanced_loss: bool = False
    track: str = "ta36"
    num_classes: int = NUM_CLASSES

    @classmethod
    def load(cls, path: Path) -> "Config":
        values = json.loads(path.read_text(encoding="utf-8"))
        values["spacing_mm"] = tuple(values["spacing_mm"])
        values["patch_size"] = tuple(values["patch_size"])
        config = cls(**values)
        if config.track not in ("ta36", "tb56"):
            raise ValueError("track must be 'ta36' or 'tb56'")
        if config.num_classes < 2:
            raise ValueError("num_classes must be at least 2")
        if not isinstance(config.class_balanced_loss, bool):
            raise TypeError("class_balanced_loss must be a boolean")
        if len(config.patch_size) != 3 or any(
            n < 8 or n % 8 for n in config.patch_size
        ):
            raise ValueError("patch_size must contain three positive multiples of 8")
        if len(config.spacing_mm) != 3 or any(
            not 0 < s < float("inf") for s in config.spacing_mm
        ):
            raise ValueError("spacing_mm must contain three positive finite spacings")
        if config.kernel_size not in (3, 5) or config.base_channels < 2:
            raise ValueError("Use kernel_size 3 or 5 and at least two base channels")
        if config.seed < 0 or config.epochs < 1 or config.steps_per_epoch < 1:
            raise ValueError("Use a nonnegative seed and positive training duration")
        if not 0 < config.learning_rate < float(
            "inf"
        ) or not 0 <= config.weight_decay < float("inf"):
            raise ValueError(
                "Use a positive learning_rate and nonnegative weight_decay"
            )
        if not 0 <= config.foreground_probability <= 1 or not 0 <= config.overlap < 1:
            raise ValueError(
                "foreground_probability must be in [0, 1] and overlap in [0, 1)"
            )
        return config
