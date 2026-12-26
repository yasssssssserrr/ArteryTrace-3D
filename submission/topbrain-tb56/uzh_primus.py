"""Build the PrimusV3S network of the UZH TA36 ensemble.

Adapted from https://github.com/huanghoujing/TopAneu_VesselSeg_UZH_Docker (container released
under CC BY 4.0 at https://zenodo.org/records/21959166). Training-only branches are left out.
"""

from unittest.mock import patch

from dynamic_network_architectures.architectures import primus
from dynamic_network_architectures.building_blocks.patch_encode_decode import LayerNormNd, PatchDecode
from dynamic_network_architectures.building_blocks.simple_conv_blocks import StackedConvBlocks
from torch import nn


class FullResolutionDecode(PatchDecode):
    def __init__(self, *args, head_width, **kwargs):
        super().__init__(*args, **kwargs)
        last = self.decode[-1]
        self.upsample = nn.Sequential(
            nn.ConvTranspose3d(last.in_channels, head_width, kernel_size=last.stride, stride=last.stride),
            LayerNormNd(head_width), nn.GELU(),
        )
        self.head = StackedConvBlocks(1, nn.Conv3d, head_width, head_width, 3, 1,
                                      norm_op=LayerNormNd, nonlin=nn.GELU)
        self.classifier = nn.Conv3d(head_width, last.out_channels, kernel_size=1)
        self.decode = self.decode[:-1]
        # Unused for prediction, but part of the released weights.
        self.ds_heads = nn.ModuleList(nn.Conv3d(stage[0].out_channels, last.out_channels, 1)
                                      for stage in self.decode)

    def forward(self, x):
        for stage in self.decode:
            x = stage(x)
        return self.classifier(self.head(self.upsample(x)))


def build_primus(spec, classes):
    if spec["variant"] != "V3S" or spec["head_convs"] != 1 or not spec["deep_supervision"]:
        raise ValueError(f"Unsupported Primus settings: {spec}")

    def decode(*args, **kwargs):
        return FullResolutionDecode(*args, head_width=spec["head_width"], **kwargs)

    with patch.object(primus, "PatchDecode", decode):
        return primus.PrimusV3S(1, classes, patch_embed_size=(8, 8, 8), input_shape=tuple(spec["patch_size"]),
                                drop_path_rate=0.2, scale_attn_inner=True, init_values=0.1)
