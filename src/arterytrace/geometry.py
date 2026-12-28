from pathlib import Path

import nibabel as nib
import numpy as np

NUM_CLASSES = 57  # Background and 56 vessels
# TB56 leaves veins unlabeled in MRA and external carotid vessels unlabeled in CTA.
ABSENT_VESSELS = {"mr": (37, 48), "ct": (49, 56)}


def load_volume(path: Path) -> nib.Nifti1Image:
    volume = nib.load(path)
    if len(volume.shape) != 3 or any(n == 0 for n in volume.shape):
        raise ValueError(
            f"Expected a nonempty scalar 3D scan at {path}, got {volume.shape}"
        )
    affine = volume.affine
    if not np.isfinite(affine).all() or abs(np.linalg.det(affine[:3, :3])) < 1e-8:
        raise ValueError(f"Invalid voxel-to-world affine at {path}")
    return volume


def require_same_grid(
    first: nib.Nifti1Image, second: nib.Nifti1Image, context: str
) -> None:
    if first.shape != second.shape or not np.allclose(
        first.affine, second.affine, rtol=0, atol=1e-4
    ):
        raise ValueError(f"Native shape or affine mismatch for {context}")


def label_array(volume: nib.Nifti1Image, context: str) -> np.ndarray:
    values = np.asanyarray(volume.dataobj)
    if not np.isfinite(values).all() or values.min() < 0 or values.max() >= NUM_CLASSES:
        raise ValueError(f"Expected label IDs 0–{NUM_CLASSES - 1} for {context}")
    if values.dtype.kind not in "ui" and not np.equal(values, np.floor(values)).all():
        raise ValueError(f"Found fractional label IDs for {context}")
    return np.asarray(values, dtype=np.uint8)


def mask_absent_vessels(labels: np.ndarray, modality: str) -> np.ndarray:
    """Set TB56 classes that are never labeled in this modality to background."""
    if modality not in ABSENT_VESSELS:
        raise ValueError(f"Unknown angiography modality: {modality}")
    first, last = ABSENT_VESSELS[modality]
    return np.where((labels >= first) & (labels <= last), 0, labels).astype(labels.dtype)
