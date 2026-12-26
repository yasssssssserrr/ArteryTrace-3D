"""Mirror training patches left to right together with their R-/L- labels."""

import torch


class SwapSides:
    """Runs before nnU-Net's own transforms. Assumes the left-right axis is the last one."""

    def __init__(self, labels, probability=0.5):
        table = torch.arange(max(labels.values()) + 1, dtype=torch.int16)
        for name, value in labels.items():
            if name.startswith(("R-", "L-")):
                table[value] = labels[("L-" if name[0] == "R" else "R-") + name[2:]]
        self.table = table
        self.probability = probability

    def __call__(self, image, segmentation, **data):
        if torch.rand(1).item() < self.probability:
            image, segmentation = image.flip(-1), segmentation.flip(-1)
            # Padding outside the scan is -1 and must stay -1.
            swapped = self.table[segmentation.clamp(min=0).long()].to(segmentation)
            segmentation = torch.where(segmentation < 0, segmentation, swapped)
        return {"image": image, "segmentation": segmentation, **data}
