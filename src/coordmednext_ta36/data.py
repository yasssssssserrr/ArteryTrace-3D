import hashlib
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .config import FOLD, NUM_CLASSES, NUM_FOLDS, Config
from .geometry import (
    label_array,
    load_volume,
    preprocess_image,
    require_same_grid,
    resample_labels,
)

IMAGES_DIR = "imagesTr_topbrain"
LABELS_DIR = "labelsTr_topbrain_v2_topaneu36class"
TB56_LABELS_DIRS = (
    "labelsTr_TB56",
    "labelsTr_topbrain_v2",
    "labelsTr_topbrain_v2_tb56",
    "labelsTr_topbrain_56class",
    "labelsTr_topbrain",
)
IMAGE_NAME = re.compile(
    r"(?P<case>topcow_(?P<modality>ct|mr)_(?P<patient>[0-9]+))_0000\.nii\.gz"
)


@dataclass(frozen=True)
class Case:
    id: str
    patient: str
    modality: str
    image: Path
    label: Path


def resolve_labels_dir(root: Path, track: str = "ta36") -> Path:
    if track == "ta36":
        return root / LABELS_DIR
    for candidate in TB56_LABELS_DIRS:
        path = root / candidate
        if path.is_dir():
            return path
    return root / TB56_LABELS_DIRS[0]


def discover_cases(root: Path, track: str = "ta36") -> list[Case]:
    images = root / IMAGES_DIR
    labels = resolve_labels_dir(root, track)
    if not images.is_dir() or not labels.is_dir():
        raise ValueError(f"Expected {IMAGES_DIR} and {labels.name} inside {root}")
    cases = []
    for path in sorted(images.glob("*.nii.gz")):
        match = IMAGE_NAME.fullmatch(path.name)
        if not match:
            raise ValueError(f"Unexpected TopBrain image filename: {path.name}")
        label = labels / f"{match['case']}.nii.gz"
        if not label.is_file():
            raise ValueError(f"Missing {track.upper()} label for {path.name}: {label}")
        cases.append(
            Case(match["case"], match["patient"], match["modality"], path, label)
        )
    extra_labels = set(labels.glob("*.nii.gz")) - {case.label for case in cases}
    if extra_labels:
        raise ValueError(
            f"{track.upper()} labels without matching images: {sorted(p.name for p in extra_labels)}"
        )
    return cases


def fold_assignment(cases: list[Case], seed: int) -> list[list[str]]:
    modalities: dict[str, set[str]] = {}
    for case in cases:
        pair = modalities.setdefault(case.patient, set())
        if case.modality in pair:
            raise ValueError(f"Duplicate {case.modality} for patient {case.patient}")
        pair.add(case.modality)
    incomplete = sorted(
        patient for patient, pair in modalities.items() if pair != {"ct", "mr"}
    )
    if incomplete:
        raise ValueError(f"Missing CTA/MRA pair for patients: {incomplete}")
    if len(modalities) < NUM_FOLDS:
        raise ValueError(f"Need at least {NUM_FOLDS} complete patient pairs")
    patients = np.random.default_rng(seed).permutation(sorted(modalities))
    return [sorted(fold.tolist()) for fold in np.array_split(patients, NUM_FOLDS)]


def write_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    for attempt in range(5):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            if attempt == 4:
                raise
            time.sleep(0.05)


def prepare(root: Path, cache: Path, config: Config) -> Path:
    root = root.resolve()
    cases = discover_cases(root, track=config.track)
    folds = fold_assignment(cases, config.seed)
    cache.mkdir(parents=True, exist_ok=True)
    manifest_path = cache / "manifest.json"
    if manifest_path.exists():
        raise FileExistsError(
            f"Prepared cache already exists at {cache}. Use it or choose a new cache."
        )

    records = []
    for index, case in enumerate(cases, 1):
        image = load_volume(case.image)
        label = load_volume(case.label)
        require_same_grid(image, label, case.id)
        native_mask = label_array(label, case.id, num_classes=config.num_classes)
        volume, grid = preprocess_image(image, case.modality, config.spacing_mm)
        working_mask = resample_labels(native_mask, label.affine, grid)
        case_cache = cache / case.id
        case_cache.mkdir(exist_ok=True)
        np.save(
            case_cache / "image.npy", np.ascontiguousarray(volume), allow_pickle=False
        )
        np.save(
            case_cache / "label.npy",
            np.ascontiguousarray(working_mask),
            allow_pickle=False,
        )
        foreground = np.flatnonzero(working_mask).astype(np.int32)
        classes = working_mask.flat[foreground]
        order = np.argsort(classes, kind="stable")
        np.save(case_cache / "foreground.npy", foreground[order], allow_pickle=False)
        counts = np.bincount(classes, minlength=config.num_classes)
        missing_labels = sorted(
            set(np.unique(native_mask)) - {0} - set(np.flatnonzero(counts))
        )
        records.append(
            {
                "id": case.id,
                "patient": case.patient,
                "modality": case.modality,
                "split": "validation" if case.patient in folds[FOLD] else "train",
                "image": case.image.relative_to(root).as_posix(),
                "label": case.label.relative_to(root).as_posix(),
                "native_shape": list(image.shape),
                "native_spacing_mm": nib_spacing(image.affine),
                "working_shape": list(grid[0]),
                "working_affine": grid[1].tolist(),
                "foreground_counts": counts.tolist(),
                "labels_lost_on_resample": [int(value) for value in missing_labels],
            }
        )
        print(f"Prepared {index}/{len(cases)} {case.id} {grid[0]}", flush=True)

    write_json(
        manifest_path,
        {
            "fold": FOLD,
            "track": config.track,
            "num_classes": config.num_classes,
            "patient_folds": folds,
            "cases": records,
            "dataset_root": str(root),
            "seed": config.seed,
            "spacing_mm": list(config.spacing_mm),
        },
    )
    return manifest_path


def nib_spacing(affine: np.ndarray) -> list[float]:
    return np.linalg.norm(affine[:3, :3], axis=0).tolist()


def load_manifest(cache: Path) -> tuple[dict, str]:
    content = (cache / "manifest.json").read_bytes()
    manifest = json.loads(content)
    if manifest["fold"] != FOLD:
        raise ValueError(f"Expected a Fold {FOLD} manifest")
    return manifest, hashlib.sha256(content).hexdigest()


def coordinate_channels(
    image: torch.Tensor, shape: tuple, starts: list[tuple]
) -> torch.Tensor:
    # image is [B,1,X,Y,Z]. Spatial axes follow the canonical RAS voxel axes.
    batch = []
    size = image.shape[2:]
    for start in starts:
        axes = [
            2
            * torch.arange(
                offset, offset + length, dtype=image.dtype, device=image.device
            ).clamp(max=full_size - 1)
            / max(full_size - 1, 1)
            - 1
            if full_size > 1
            else image.new_zeros(length)
            for offset, length, full_size in zip(start, size, shape)
        ]
        batch.append(torch.stack(torch.meshgrid(*axes, indexing="ij")))
    return torch.cat((image, torch.stack(batch)), dim=1)


def crop_patch(
    array: np.ndarray, start: tuple[int, ...], size: tuple[int, ...]
) -> np.ndarray:
    patch = array[
        tuple(slice(offset, offset + length) for offset, length in zip(start, size))
    ]
    padding = tuple((0, length - actual) for length, actual in zip(size, patch.shape))
    if any(right for _, right in padding):
        return np.pad(patch, padding)
    return np.array(patch, copy=True)


def sample_patch(cache: Path, case: dict, config: Config, rng: np.random.Generator):
    case_dir = cache / case["id"]
    image = np.load(case_dir / "image.npy", mmap_mode="r", allow_pickle=False)
    labels = np.load(case_dir / "label.npy", mmap_mode="r", allow_pickle=False)
    counts = np.asarray(case["foreground_counts"])
    size = np.asarray(config.patch_size)
    shape = np.asarray(image.shape)
    last_start = np.maximum(0, shape - size)
    if counts.any() and rng.random() < config.foreground_probability:
        # Choose a present class uniformly, then choose one of its voxels uniformly.
        label = rng.choice(np.flatnonzero(counts))
        first = counts[:label].sum()
        foreground = np.load(
            case_dir / "foreground.npy", mmap_mode="r", allow_pickle=False
        )
        center = np.unravel_index(
            foreground[rng.integers(first, first + counts[label])], image.shape
        )
        jitter = rng.integers(-(size // 4), size // 4 + 1)
        start = tuple(np.clip(center - size // 2 + jitter, 0, last_start))
    else:
        start = tuple(rng.integers(0, last_start + 1))
    x = torch.from_numpy(crop_patch(image, start, config.patch_size))[None, None]
    y = torch.from_numpy(crop_patch(labels, start, config.patch_size))[
        None, None
    ].long()
    if config.coordinates:
        x = coordinate_channels(x, image.shape, [start])
    return x, y
