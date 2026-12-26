"""Use the Fold 0 artery masks to learn vessel features before multiclass training."""

import torch
from nnunetv2.training.nnUNetTrainer.variants.data_augmentation.nnUNetTrainerNoMirroring import (
    nnUNetTrainerNoMirroring,
)


class nnUNetTrainerTA36BinaryVessels(nnUNetTrainerNoMirroring):
    def __init__(
        self, plans: dict, configuration: str, fold: int, dataset_json: dict,
        device: torch.device = torch.device("cuda"),
    ):
        # nnU-Net's region transform collapses labels after sampling, on the same scan cache.
        foreground = sorted(value for value in dataset_json["labels"].values() if value)
        if foreground not in (list(range(1, 37)), list(range(1, 57))):
            raise ValueError("Binary pretraining requires the full TA36 (1..36) or TB56 (1..56) label map")
        dataset_json = dict(
            dataset_json,
            labels={"background": 0, "vessels": foreground},
            regions_class_order=[1],
        )
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = 100


class nnUNetTrainerTA36VesselInitialized(nnUNetTrainerNoMirroring):
    """Keep weights and scores from the warm-start experiment in a separate run."""
