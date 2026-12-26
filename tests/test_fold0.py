import json
from dataclasses import replace
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
import torch
from monai.losses import DiceCELoss, DiceLoss

from coordmednext_ta36.config import Config
from coordmednext_ta36.data import (
    IMAGES_DIR,
    LABELS_DIR,
    discover_cases,
    fold_assignment,
    load_manifest,
    prepare,
)
from coordmednext_ta36.evaluate import evaluate_fold
from coordmednext_ta36.geometry import label_array, require_same_grid, save_native_mask
from coordmednext_ta36.predict import predict_fold, predict_volume
from coordmednext_ta36.train import segmentation_loss, train


@pytest.fixture
def dataset(tmp_path):
    root = tmp_path / "release"
    (root / IMAGES_DIR).mkdir(parents=True)
    (root / LABELS_DIR).mkdir()
    # LPS storage and nonzero origin exercise orientation and native-grid output.
    affine = np.diag([-0.5, -0.5, 0.5, 1.0])
    angle = np.deg2rad(4)
    affine[:2, :2] = 0.5 * np.array(
        [[-np.cos(angle), np.sin(angle)], [-np.sin(angle), -np.cos(angle)]]
    )
    affine[:3, 3] = [10.0, -20.0, 30.0]
    labels = np.zeros((17, 15, 13), dtype=np.uint8)
    labels[3:12, 4:7, 5:8] = 1
    labels[11:14, 6:8, 6:8] = 8
    for patient in range(1, 6):
        for modality in ("ct", "mr"):
            name = f"topcow_{modality}_{patient:03d}"
            image = labels.astype(np.float32) * 40 + patient
            nib.save(
                nib.Nifti1Image(image, affine),
                root / IMAGES_DIR / f"{name}_0000.nii.gz",
            )
            nib.save(
                nib.Nifti1Image(labels, affine), root / LABELS_DIR / f"{name}.nii.gz"
            )
    return root


@pytest.fixture
def config():
    base = Config.load(Path(__file__).resolve().parents[1] / "configs" / "fold0.json")
    return replace(
        base,
        spacing_mm=(0.5, 0.5, 0.5),
        patch_size=(16, 16, 16),
        base_channels=2,
        epochs=1,
        steps_per_epoch=1,
        amp=False,
    )


def test_grouped_split_repeats_and_rejects_missing_pair(dataset):
    cases = discover_cases(dataset)
    folds = fold_assignment(cases, seed=2026)
    assert folds == fold_assignment(list(reversed(cases)), seed=2026)
    assert sorted(patient for fold in folds for patient in fold) == [
        "001",
        "002",
        "003",
        "004",
        "005",
    ]
    with pytest.raises(ValueError, match="Missing CTA/MRA pair"):
        fold_assignment(cases[:-1], seed=2026)


def test_overlapping_windows_see_identical_global_coordinates(config):
    class Laterality(torch.nn.Module):
        def forward(self, image):
            right = image[:, 1:2]
            return torch.cat((-right, right), dim=1)

    image = np.zeros((33, 14, 29), dtype=np.float32)
    result = predict_volume(Laterality(), image, config, torch.device("cpu"))
    expected = np.broadcast_to(np.arange(33)[:, None, None] > 16, image.shape)
    np.testing.assert_array_equal(result, expected)


def test_deterministic_loss_matches_monai_dice_ce():
    rng = torch.Generator().manual_seed(7)
    logits = torch.randn((1, 37, 4, 4, 4), generator=rng)
    mask = torch.randint(0, 37, (1, 1, 4, 4, 4), generator=rng)
    dice = DiceLoss(include_background=False, to_onehot_y=True)
    expected = DiceCELoss(include_background=False, to_onehot_y=True, softmax=True)(
        logits, mask
    )
    torch.testing.assert_close(segmentation_loss(dice, logits, mask), expected)


def test_balanced_loss_uses_present_classes_and_handles_background_only():
    dice = DiceLoss(
        include_background=False, to_onehot_y=True, batch=True, reduction="none"
    )
    logits = torch.arange(24, dtype=torch.float32).reshape(1, 4, 1, 2, 3) / 8
    mask = torch.tensor([[[[[0, 0, 0], [1, 1, 2]]]]])
    log_probabilities = logits.log_softmax(1)
    dice_errors = dice(log_probabilities.exp(), mask).flatten()
    nll = -log_probabilities.gather(1, mask)
    expected_ce = (
        nll[mask == 0].mean() / 2 + (nll[mask == 1].mean() + nll[mask == 2].mean()) / 4
    )
    actual = segmentation_loss(dice, logits, mask, class_balanced=True)
    torch.testing.assert_close(actual, dice_errors[:2].mean() + expected_ce)

    background = torch.zeros_like(mask)
    actual = segmentation_loss(dice, logits, background, class_balanced=True)
    torch.testing.assert_close(actual, -log_probabilities[:, 0].mean())


def test_training_and_prediction_on_native_grid(dataset, config, tmp_path):
    torch.set_num_threads(2)
    cache = tmp_path / "cache"
    prepare(dataset, cache, config)
    manifest, _ = load_manifest(cache)
    validation = [case for case in manifest["cases"] if case["split"] == "validation"]
    assert len({case["patient"] for case in validation}) == 1
    assert {case["modality"] for case in validation} == {"ct", "mr"}
    assert not {case["patient"] for case in validation} & {
        case["patient"] for case in manifest["cases"] if case["split"] == "train"
    }
    device = torch.device("cpu")
    checkpoint = train(cache, tmp_path / "run", config, device, resume=False)
    second_checkpoint = train(cache, tmp_path / "repeat", config, device, resume=False)
    first = torch.load(checkpoint, weights_only=True)
    second = torch.load(second_checkpoint, weights_only=True)
    assert first["history"] == second["history"]
    assert all(
        torch.equal(value, second["model"][name])
        for name, value in first["model"].items()
    )
    del first["config"]["class_balanced_loss"]
    torch.save(first, checkpoint)
    assert train(cache, tmp_path / "run", config, device, resume=True) == checkpoint
    predictions = tmp_path / "predictions"
    predict_fold(cache, checkpoint, predictions, device)
    for case in validation:
        native = nib.load(dataset / case["label"])
        predicted = nib.load(predictions / f"{case['id']}.nii.gz")
        require_same_grid(native, predicted, case["id"])
        assert predicted.get_data_dtype() == np.uint8
        label_array(predicted, case["id"])


def test_official_evaluator_and_oblique_round_trip(dataset, config, tmp_path):
    pytest.importorskip("topbrain25_eval")

    # The test runner may use a local Docker container, unlike Grand Challenge.
    # Force the upstream evaluator's explicit-path mode for this local fixture.
    from topbrain25_eval import base_algorithm

    cache = tmp_path / "cache"
    prepare(dataset, cache, config)
    manifest, _ = load_manifest(cache)
    predictions = tmp_path / "predictions"
    predictions.mkdir()
    for case in manifest["cases"]:
        if case["split"] != "validation":
            continue
        native = nib.load(dataset / case["label"])
        working = np.load(cache / case["id"] / "label.npy")
        path = predictions / f"{case['id']}.nii.gz"
        save_native_mask(working, np.asarray(case["working_affine"]), native, path)
        np.testing.assert_array_equal(
            np.asanyarray(nib.load(path).dataobj), np.asanyarray(native.dataobj)
        )
    output = tmp_path / "metrics"
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(base_algorithm, "is_docker", lambda: False)
        evaluate_fold(cache, predictions, output)
    summary = json.loads((output / "summary.json").read_text())
    assert (output / "metrics.json").is_file()
    assert summary["pooled"]["cases"] == 2
    assert summary["ct"]["metrics"]["dice"]["std"] is None
    for group in ("pooled", "ct", "mr"):
        assert len(summary[group]["metrics"]) == 12
        assert summary[group]["metrics"]["dice"]["mean"] == pytest.approx(1.0)
        assert summary[group]["metrics"]["hd95_mm"]["mean"] == pytest.approx(0.0)


def test_tb56_config_model_and_label_range(tmp_path):
    from coordmednext_ta36.data import resolve_labels_dir
    from coordmednext_ta36.model import CoordMedNeXt

    tb56_cfg = Config.load(Path(__file__).resolve().parents[1] / "configs" / "fold0-tb56.json")
    assert tb56_cfg.track == "tb56"
    assert tb56_cfg.num_classes == 57

    small_cfg = replace(tb56_cfg, base_channels=2, patch_size=(16, 16, 16))
    model = CoordMedNeXt(small_cfg)
    out = model(torch.zeros((1, 4, 16, 16, 16)))
    assert out.shape == (1, 57, 16, 16, 16)

    arr = np.zeros((4, 4, 4), dtype=np.uint8)
    arr[0, 0, 0] = 56
    nii = nib.Nifti1Image(arr, np.eye(4))
    assert label_array(nii, "tb56-ok", num_classes=57).max() == 56

    bad = np.full((4, 4, 4), 57, dtype=np.uint8)
    with pytest.raises(ValueError, match="0–56"):
        label_array(nib.Nifti1Image(bad, np.eye(4)), "tb56-bad", num_classes=57)

    (tmp_path / "labelsTr_topbrain_v2").mkdir()
    assert resolve_labels_dir(tmp_path, "tb56") == tmp_path / "labelsTr_topbrain_v2"


def test_evaluator_checkout_must_match_recorded_revision(monkeypatch):
    from coordmednext_ta36 import evaluate

    package = Path(pytest.importorskip("topbrain25_eval").__file__).resolve().parent
    evaluate.require_evaluator_revision(package)
    monkeypatch.setattr(evaluate, "EVALUATOR_REVISION", "0" * 40)
    with pytest.raises(RuntimeError, match="README"):
        evaluate.require_evaluator_revision(package)
