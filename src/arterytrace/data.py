import hashlib
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .geometry import label_array, load_volume, require_same_grid

FOLD = 0
NUM_FOLDS = 5
SEED = 2026
IMAGES_DIR = "imagesTr_topbrain"
LABELS_DIR = "labelsTr_TB56"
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


def discover_cases(root: Path) -> list[Case]:
    images = root / IMAGES_DIR
    labels = root / LABELS_DIR
    if not images.is_dir() or not labels.is_dir():
        raise ValueError(f"Expected {IMAGES_DIR} and {labels.name} inside {root}")
    cases = []
    for path in sorted(images.glob("*.nii.gz")):
        match = IMAGE_NAME.fullmatch(path.name)
        if not match:
            raise ValueError(f"Unexpected TopBrain image filename: {path.name}")
        label = labels / f"{match['case']}.nii.gz"
        if not label.is_file():
            raise ValueError(f"Missing TB56 label for {path.name}: {label}")
        cases.append(
            Case(match["case"], match["patient"], match["modality"], path, label)
        )
    extra_labels = set(labels.glob("*.nii.gz")) - {case.label for case in cases}
    if extra_labels:
        raise ValueError(
            f"TB56 labels without matching images: {sorted(p.name for p in extra_labels)}"
        )
    return cases


def fold_assignment(cases: list[Case]) -> list[list[str]]:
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
    patients = np.random.default_rng(SEED).permutation(sorted(modalities))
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


def prepare(root: Path, cache: Path) -> Path:
    root = root.resolve()
    cases = discover_cases(root)
    folds = fold_assignment(cases)
    manifest_path = cache / "manifest.json"
    if manifest_path.exists():
        raise FileExistsError(
            f"{manifest_path} already exists. Use it or choose a new --cache folder."
        )

    records = []
    for case in cases:
        image = load_volume(case.image)
        label = load_volume(case.label)
        require_same_grid(image, label, case.id)
        if not np.isfinite(np.asanyarray(image.dataobj)).all():
            raise ValueError(f"Non-finite image intensities in {case.image}")
        label_array(label, case.id)
        records.append(
            {
                "id": case.id,
                "patient": case.patient,
                "modality": case.modality,
                "split": "validation" if case.patient in folds[FOLD] else "train",
                "image": case.image.relative_to(root).as_posix(),
                "label": case.label.relative_to(root).as_posix(),
            }
        )

    cache.mkdir(parents=True, exist_ok=True)
    write_json(
        manifest_path,
        {
            "fold": FOLD,
            "patient_folds": folds,
            "cases": records,
            "dataset_root": str(root),
            "seed": SEED,
        },
    )
    return manifest_path


def load_manifest(cache: Path) -> tuple[dict, str]:
    content = (cache / "manifest.json").read_bytes()
    manifest = json.loads(content)
    if manifest["fold"] != FOLD:
        raise ValueError(f"Expected a Fold {FOLD} manifest")
    return manifest, hashlib.sha256(content).hexdigest()
