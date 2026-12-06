"""TA36 full-resolution centerline recall experiment for nnU-Net v2.8.1."""

import torch
from torch import nn
from batchgeneratorsv2.transforms.base.basic_transform import BasicTransform
from batchgeneratorsv2.transforms.utils.compose import ComposeTransforms
from nnunetv2.training.nnUNetTrainer.variants.data_augmentation.nnUNetTrainerNoMirroring import (
    nnUNetTrainerNoMirroring,
)
from scipy.ndimage import binary_dilation
from skimage.morphology import skeletonize


class AddCenterlineTarget(BasicTransform):
    def apply(self, data_dict, **params):
        target = data_dict["segmentation"]
        finest = target[0] if isinstance(target, (list, tuple)) else target
        foreground = finest[0].numpy() > 0
        # Restrict the dilated skeleton to labeled vessels and keep their artery IDs.
        centerline = binary_dilation(skeletonize(foreground), iterations=2) & foreground
        augmented = torch.cat((finest, finest * torch.from_numpy(centerline)))
        data_dict["segmentation"] = (
            [augmented, *target[1:]] if isinstance(target, (list, tuple)) else augmented
        )
        return data_dict


class DiceCEWithCenterlineRecall(nn.Module):
    def __init__(self, base_loss):
        super().__init__()
        self.base_loss = base_loss

    def forward(self, logits, targets):
        deep_supervision = isinstance(targets, (list, tuple))
        finest = targets[0] if deep_supervision else targets
        if finest.shape[1] == 1:
            return self.base_loss(logits, targets)
        labels = finest[:, :1]
        base_targets = [labels, *targets[1:]] if deep_supervision else labels
        base = self.base_loss(logits, base_targets)
        fullres = logits[0] if deep_supervision else logits
        centerline_classes = finest[:, 1]
        on_centerline = centerline_classes > 0
        artery_ids = centerline_classes[on_centerline].long()
        scores = fullres.movedim(1, -1)[on_centerline].float().softmax(dim=1)
        probabilities = scores.gather(1, artery_ids.unsqueeze(1)).squeeze(1)
        counts = probabilities.new_zeros(fullres.shape[1]).scatter_add_(
            0, artery_ids, torch.ones_like(probabilities)
        )
        totals = torch.zeros_like(counts).scatter_add_(0, artery_ids, probabilities)
        present = counts > 0
        recall_error = ((1 - totals / counts.clamp_min(1)) * present).sum()
        return base + 0.1 * recall_error / present.sum().clamp_min(1)


class nnUNetTrainerTA36CenterlineRecall(nnUNetTrainerNoMirroring):
    @staticmethod
    def get_training_transforms(*args, **kwargs):
        transforms = nnUNetTrainerNoMirroring.get_training_transforms(*args, **kwargs)
        return ComposeTransforms([transforms, AddCenterlineTarget()])

    def _build_loss(self):
        return DiceCEWithCenterlineRecall(super()._build_loss())
