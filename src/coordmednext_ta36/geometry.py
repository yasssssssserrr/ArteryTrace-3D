from pathlib import Path

import nibabel as nib
import numpy as np
from nibabel.processing import resample_from_to

from .config import NUM_CLASSES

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


def label_array(
    volume: nib.Nifti1Image, context: str, num_classes: int = NUM_CLASSES
) -> np.ndarray:
    values = np.asanyarray(volume.dataobj)
    if not np.isfinite(values).all() or values.min() < 0 or values.max() >= num_classes:
        raise ValueError(f"Expected label IDs 0–{num_classes - 1} for {context}")
    if values.dtype.kind not in "ui" and not np.equal(values, np.floor(values)).all():
        raise ValueError(f"Found fractional label IDs for {context}")
    return np.asarray(values, dtype=np.uint8)


def mask_absent_vessels(labels: np.ndarray, modality: str) -> np.ndarray:
    """Set TB56 classes that are never labeled in this modality to background."""
    if modality not in ABSENT_VESSELS:
        raise ValueError(f"Unknown angiography modality: {modality}")
    first, last = ABSENT_VESSELS[modality]
    return np.where((labels >= first) & (labels <= last), 0, labels).astype(labels.dtype)


def target_grid(
    canonical: nib.Nifti1Image, spacing: tuple[float, ...]
) -> tuple[tuple, np.ndarray]:
    # Keep the canonical axis directions and the physical center of the image.
    original_spacing = nib.affines.voxel_sizes(canonical.affine)
    original_extent = np.array(canonical.shape) - 1
    extent = np.rint(original_extent * original_spacing / spacing).astype(int)
    affine = canonical.affine.copy()
    affine[:3, :3] *= np.asarray(spacing) / original_spacing
    center = nib.affines.apply_affine(canonical.affine, original_extent / 2)
    affine[:3, 3] = center - affine[:3, :3] @ (extent / 2)
    return tuple(int(size) for size in extent + 1), affine


def normalize_image(image: np.ndarray, modality: str) -> np.ndarray:
    if modality == "ct":
        low, high = -100.0, 1000.0
    elif modality == "mr":
        nonzero = image[image != 0]
        if not nonzero.size:
            return np.zeros_like(image)
        low, high = np.percentile(nonzero, (0.5, 99.5))
    else:
        raise ValueError(f"Unknown angiography modality: {modality}")
    if high <= low:
        return np.zeros_like(image)
    normalized = np.clip((image - low) / (high - low), 0.0, 1.0).astype(
        np.float32, copy=False
    )
    if modality == "mr":
        normalized[image == 0] = 0
    return normalized


def preprocess_image(
    native: nib.Nifti1Image, modality: str, spacing: tuple[float, ...]
):
    canonical = nib.as_closest_canonical(native)
    grid = target_grid(canonical, spacing)
    image = canonical.get_fdata(dtype=np.float32, caching="unchanged")
    if not np.isfinite(image).all():
        raise ValueError(f"Non-finite image intensities in {native.get_filename()}")
    source = nib.Nifti1Image(image, canonical.affine)
    resampled = resample_from_to(source, grid, order=1, mode="nearest")
    return normalize_image(np.asarray(resampled.dataobj), modality), grid


def resample_labels(labels: np.ndarray, affine: np.ndarray, grid: tuple) -> np.ndarray:
    source = nib.Nifti1Image(labels, affine)
    resampled = resample_from_to(source, grid, order=0, mode="nearest")
    return np.asarray(resampled.dataobj, dtype=np.uint8)


def save_native_mask(
    labels: np.ndarray, affine: np.ndarray, native: nib.Nifti1Image, path: Path
) -> None:
    mask = resample_labels(labels, affine, (native.shape, native.affine))
    header = native.header.copy()
    header.set_data_dtype(np.uint8)
    result = nib.Nifti1Image(mask, native.affine, header=header)
    result.header.set_slope_inter(1.0, 0.0)
    temporary = path.with_name(f".{path.name}.tmp.nii.gz")
    nib.save(result, temporary)
    temporary.replace(path)
