"""250 epochs without plain mirroring, but with left-right copies that swap R-/L- labels."""

from batchgeneratorsv2.transforms.utils.compose import ComposeTransforms
from nnunetv2.training.nnUNetTrainer.variants.training_length.nnUNetTrainer_Xepochs_NoMirroring import (
    nnUNetTrainer_250epochs_NoMirroring,
)
from side_swap import SwapSides


class nnUNetTrainer_250epochs_SideSwap(nnUNetTrainer_250epochs_NoMirroring):
    def get_training_transforms(self, *args, **kwargs):
        if list(self.plans_manager.transpose_forward) != [0, 1, 2]:
            raise ValueError("Side swapping needs the left-right axis to be the last one")
        transforms = super().get_training_transforms(*args, **kwargs)
        return ComposeTransforms([SwapSides(self.dataset_json["labels"]), transforms])
