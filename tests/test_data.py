import json
import shutil
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from arterytrace import evaluate
from arterytrace.data import IMAGES_DIR, LABELS_DIR, discover_cases, fold_assignment, load_manifest, prepare
from arterytrace.geometry import label_array


@pytest.fixture
def dataset(tmp_path):
    root = tmp_path / "release"
    (root / IMAGES_DIR).mkdir(parents=True)
    (root / LABELS_DIR).mkdir()
    # LPS storage, a small rotation and a nonzero origin, as in real scans.
    affine = np.diag([-0.5, -0.5, 0.5, 1.0])
    angle = np.deg2rad(4)
    affine[:2, :2] = 0.5 * np.array(
        [[-np.cos(angle), np.sin(angle)], [-np.sin(angle), -np.cos(angle)]]
    )
    affine[:3, 3] = [10.0, -20.0, 30.0]
    for modality, new_vessel in (("ct", 37), ("mr", 56)):
        labels = np.zeros((17, 15, 13), dtype=np.uint8)
        labels[3:12, 4:7, 5:8] = 1
        labels[11:14, 6:8, 6:8] = 8
        labels[3:12, 10:13, 5:8] = new_vessel
        for patient in range(1, 6):
            name = f"topcow_{modality}_{patient:03d}"
            image = labels.astype(np.float32) * 40 + patient
            nib.save(nib.Nifti1Image(image, affine), root / IMAGES_DIR / f"{name}_0000.nii.gz")
            nib.save(nib.Nifti1Image(labels, affine), root / LABELS_DIR / f"{name}.nii.gz")
    return root


def test_grouped_split_repeats_and_rejects_missing_pair(dataset):
    cases = discover_cases(dataset)
    folds = fold_assignment(cases)
    assert folds == fold_assignment(list(reversed(cases)))
    assert sorted(patient for fold in folds for patient in fold) == ["001", "002", "003", "004", "005"]
    with pytest.raises(ValueError, match="Missing CTA/MRA pair"):
        fold_assignment(cases[:-1])


def test_prepare_keeps_patients_together_and_never_overwrites(dataset, tmp_path):
    cache = tmp_path / "cache"
    prepare(dataset, cache)
    manifest, _ = load_manifest(cache)
    split = {name: [case for case in manifest["cases"] if case["split"] == name] for name in ("train", "validation")}
    assert len(split["train"]) == 8 and {case["modality"] for case in split["validation"]} == {"ct", "mr"}
    assert not {case["patient"] for case in split["train"]} & {case["patient"] for case in split["validation"]}
    with pytest.raises(FileExistsError, match="already exists"):
        prepare(dataset, cache)


def test_prepare_rejects_a_label_on_another_grid(dataset, tmp_path):
    label = dataset / LABELS_DIR / "topcow_ct_001.nii.gz"
    nib.save(nib.Nifti1Image(np.zeros((17, 15, 13), np.uint8), np.eye(4)), label)
    with pytest.raises(ValueError, match="mismatch for topcow_ct_001"):
        prepare(dataset, tmp_path / "cache")
    assert not (tmp_path / "cache").exists()


def test_prepare_rejects_a_scan_with_non_finite_values(dataset, tmp_path):
    scan = dataset / IMAGES_DIR / "topcow_mr_002_0000.nii.gz"
    native = nib.load(scan)
    values = native.get_fdata(dtype=np.float32).copy()
    values[0, 0, 0] = np.nan
    nib.save(nib.Nifti1Image(values, native.affine), scan)
    with pytest.raises(ValueError, match="Non-finite"):
        prepare(dataset, tmp_path / "cache")


def test_label_array_accepts_only_tb56_labels():
    labels = np.full((4, 4, 4), 56, dtype=np.uint8)
    assert label_array(nib.Nifti1Image(labels, np.eye(4)), "ok").max() == 56
    with pytest.raises(ValueError, match="0–56"):
        label_array(nib.Nifti1Image(labels + 1, np.eye(4)), "bad")


def test_official_evaluator_scores_perfect_masks_as_perfect(dataset, tmp_path, monkeypatch):
    pytest.importorskip("topbrain25_eval")
    # The test runner may use a local Docker container, unlike Grand Challenge.
    from topbrain25_eval import base_algorithm

    monkeypatch.setattr(base_algorithm, "is_docker", lambda: False)
    cache = tmp_path / "cache"
    prepare(dataset, cache)
    manifest, _ = load_manifest(cache)
    predictions = tmp_path / "predictions"
    predictions.mkdir()
    for case in manifest["cases"]:
        if case["split"] == "validation":
            shutil.copy2(dataset / case["label"], predictions)
    output = tmp_path / "metrics"
    evaluate.evaluate_fold(cache, predictions, output)
    summary = json.loads((output / "summary.json").read_text())
    assert (output / "metrics.json").is_file()
    assert summary["pooled"]["cases"] == 2
    assert summary["ct"]["metrics"]["dice"]["std"] is None
    for group in ("pooled", "ct", "mr"):
        assert len(summary[group]["metrics"]) == 12
        assert summary[group]["metrics"]["dice"]["mean"] == pytest.approx(1.0)
        assert summary[group]["metrics"]["hd95_mm"]["mean"] == pytest.approx(0.0)


def test_evaluator_checkout_must_match_recorded_revision(monkeypatch):
    package = Path(pytest.importorskip("topbrain25_eval").__file__).resolve().parent
    evaluate.require_evaluator_revision(package)
    monkeypatch.setattr(evaluate, "EVALUATOR_REVISION", "0" * 40)
    with pytest.raises(RuntimeError, match="README"):
        evaluate.require_evaluator_revision(package)
