import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
# The nnU-Net environment has no installed arterytrace package.
sys.path[:0] = [str(ROOT / "submission/topbrain-tb56"), str(ROOT / "src")]
import fusion


def test_fuse_matches_full_size_softmax_average(monkeypatch):
    monkeypatch.setattr(fusion, "SLAB_BYTES", 4 * 5 * 9 * 7 * 2)
    sources = [torch.randn(5, 4, 6, 5) * 3 for _ in range(3)]
    shape = (11, 9, 7)
    full = sum(F.interpolate(s[None], size=shape, mode="trilinear")[0].softmax(0) for s in sources)
    labels = fusion.fuse(iter(sources), shape)
    assert labels.dtype == np.uint8 and labels.shape == shape
    assert (labels == full.argmax(0).numpy()).mean() > 0.99


def test_most_likely_never_returns_absent_classes():
    logits = torch.zeros(4, 2, 2, 2)
    logits[3], logits[1] = 9, 5
    assert (fusion.most_likely(logits, (2, 2, 2)) == 3).all()
    assert (fusion.most_likely(logits, (2, 2, 2), absent=[3]) == 1).all()


def test_merge_keeps_arteries_and_adds_only_new_vessels():
    arteries = np.array([0, 0, 5, 5, 0], np.uint8)
    extended = np.array([0, 40, 40, 7, 7], np.uint8)
    assert fusion.merge(arteries, extended).tolist() == [0, 40, 5, 5, 0]


def test_cleanup_drops_pieces_small_for_their_vessel_only_in_new_classes():
    pytest.importorskip("nnunetv2")
    import inference

    labels = np.zeros((30, 30, 30), np.uint8)
    for label, y in ((36, 2), (37, 20)):
        labels[2:8, y:y + 6, 2:8] = label  # 216 voxels
        labels[12:15, y:y + 5, 2] = label  # 15 voxels, under a tenth
        labels[20:22, y:y + 5, 2] = label  # 10 voxels
    cleaned = inference.remove_small_components(labels)
    assert (cleaned == 36).sum() == 231 and (cleaned == 37).sum() == 216
