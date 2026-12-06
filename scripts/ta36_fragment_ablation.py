"""Fit tiny-component thresholds on training labels and score on Fold 0."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.ndimage import find_objects, label

from coordmednext_ta36.config import NUM_CLASSES
from coordmednext_ta36.data import load_manifest, write_json
from coordmednext_ta36.evaluate import evaluate_fold
from coordmednext_ta36.geometry import label_array, load_volume, save_native_mask

CONNECTIVITY = np.ones((3, 3, 3), dtype=bool)


def voxel_volume(image):
    return abs(np.linalg.det(image.affine[:3, :3]))


def fit_thresholds(root, cases):
    # Calibrate from whole labeled artery instances, with a conservative physical cap.
    volumes = {modality: [[] for _ in range(NUM_CLASSES)] for modality in ("ct", "mr")}
    for case in cases:
        image = load_volume(root / case["label"])
        counts = np.bincount(label_array(image, case["id"]).ravel(), minlength=NUM_CLASSES)
        mm3 = counts * voxel_volume(image)
        for artery in np.flatnonzero(counts[1:]) + 1:
            volumes[case["modality"]][artery].append(mm3[artery])
    return {
        modality: [min(1.0, float(np.quantile(values, 0.05))) if len(values) >= 5 else 0.0
                   for values in artery_volumes]
        for modality, artery_volumes in volumes.items()
    }


def remove_fragments(mask, mm3_per_voxel, thresholds):
    result = mask.copy()
    for artery, bounds in enumerate(find_objects(mask, max_label=NUM_CLASSES - 1), 1):
        if bounds is None or thresholds[artery] <= mm3_per_voxel:
            continue
        components, count = label(mask[bounds] == artery, structure=CONNECTIVITY)
        if count <= 1:
            continue
        sizes = np.bincount(components.ravel())
        sizes[0] = 0
        tiny = sizes * mm3_per_voxel < thresholds[artery]
        tiny[0] = False
        tiny[sizes.argmax()] = False
        result[bounds][tiny[components]] = 0
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("data/fold0"))
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest, digest = load_manifest(args.cache)
    root = Path(manifest["dataset_root"])
    train_cases = [case for case in manifest["cases"] if case["split"] == "train"]
    validation = [case for case in manifest["cases"] if case["split"] == "validation"]
    expected = {f"{case['id']}.nii.gz" for case in validation}
    if {path.name for path in args.predictions.iterdir()} != expected:
        raise ValueError("Expected exactly the Fold 0 validation masks")
    args.output.mkdir(parents=True, exist_ok=False)
    thresholds = fit_thresholds(root, train_cases)
    write_json(args.output / "thresholds.json", {
        "thresholds_mm3": thresholds,
        "manifest_sha256": digest,
        "source_predictions": str(args.predictions.resolve()),
    })
    destination = args.output / "predictions"
    with TemporaryDirectory(dir=args.output) as temporary:
        staged = Path(temporary) / "predictions"
        staged.mkdir()
        for case in validation:
            filename = f"{case['id']}.nii.gz"
            mask = load_volume(args.predictions / filename)
            original = label_array(mask, case["id"])
            filtered = remove_fragments(original, voxel_volume(mask), thresholds[case["modality"]])
            save_native_mask(filtered, mask.affine, mask, staged / filename)
            print(f"{case['id']}: removed {np.count_nonzero(original != filtered)} voxels", flush=True)
        staged.rename(destination)
    evaluate_fold(args.cache, destination, args.output / "evaluation")


if __name__ == "__main__":
    main()
