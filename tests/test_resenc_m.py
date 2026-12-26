import argparse
import json

import nibabel as nib
import numpy as np
import pytest
import torch

from scripts import resenc_m
from scripts.nnunet_trainers.output_transfer import transfer_output_layers
from scripts.nnunet_trainers.side_swap import SwapSides


def paired_manifest(tmp_path):
    lps = np.diag([-1, -1, 1, 1])
    nib.save(nib.Nifti1Image(np.zeros((2, 2, 2), np.int16), lps), tmp_path / "image.nii.gz")
    return {
        "dataset_root": str(tmp_path),
        "patient_folds": [["004"]],
        "cases": [
            {"id": f"topcow_{modality}_{patient}", "modality": modality, "patient": patient,
             "split": split, "image": "image.nii.gz", "label": "label.nii.gz"}
            for patient, split in [("002", "train"), ("004", "validation")]
            for modality in ["ct", "mr"]
        ],
    }


def test_prepare_fits_plan_on_training_pairs_only(tmp_path, monkeypatch):
    pytest.importorskip("topbrain25_eval.constants")
    manifest = paired_manifest(tmp_path)
    groups = resenc_m.fold_cases(manifest)
    raw, pre = tmp_path / "raw", tmp_path / "pre"
    raw.mkdir()
    pre.mkdir()
    calls = []

    def nn(command, *args):
        dataset = json.loads((raw / "dataset.json").read_text())
        assert dataset["numTraining"] == len(dataset["dataset"])
        assert set(dataset["labels"].values()) == set(range(37))
        calls.append((command, sorted(dataset["dataset"])))

    monkeypatch.setattr(resenc_m, "nn", nn)
    resenc_m.prepare(manifest, "hash", groups, raw, pre)
    resenc_m.prepare(manifest, "hash", groups, raw, pre)
    assert calls == [
        ("plan_and_preprocess", groups["train"]),
        ("preprocess", sorted(groups["train"] + groups["validation"])),
    ]
    assert json.loads((pre / "splits_final.json").read_text()) == [
        {"train": groups["train"], "val": groups["validation"]}
    ]
    with pytest.raises(ValueError, match="Manifest changed"):
        resenc_m.prepare(manifest, "other", groups, raw, pre)


def test_rejects_patient_in_both_groups(tmp_path):
    manifest = paired_manifest(tmp_path)
    manifest["cases"][-1]["split"] = "train"
    with pytest.raises(ValueError, match="Inconsistent Fold"):
        resenc_m.fold_cases(manifest)


@pytest.mark.parametrize("centerline_dice, run_warm_start", [(0.75, True), (0.77, False)])
def test_campaign_uses_results_to_decide_next_experiment(
    tmp_path, monkeypatch, centerline_dice, run_warm_start,
):
    calls = []

    def run_experiment(digest, validation, trainer, output):
        calls.append(trainer)
        dice = {
            resenc_m.TRAINER: 0.60,
            resenc_m.CENTERLINE_TRAINER: centerline_dice,
            resenc_m.INITIALIZED_TRAINER: 0.80,
        }[trainer]
        return {group: {"metrics": {"dice": {"mean": dice}, "cldice": {"mean": 0.84}}}
                for group in ("pooled", "ct", "mr")}

    monkeypatch.setattr(resenc_m, "RUN", tmp_path)
    monkeypatch.setattr(resenc_m, "run_experiment", run_experiment)
    monkeypatch.setattr(
        resenc_m, "evaluate_best_control",
        lambda digest, validation: {
            group: {"metrics": {"dice": {"mean": 0.61}, "cldice": {"mean": 0.83}}}
            for group in ("pooled", "ct", "mr")
        },
    )
    resenc_m.compare_experiments("split", ["topcow_mr_004"], extend=True)
    expected = [resenc_m.TRAINER, resenc_m.CENTERLINE_TRAINER]
    if run_warm_start:
        expected.append(resenc_m.INITIALIZED_TRAINER)
    assert calls == expected
    result = json.loads((tmp_path / "comparison.json").read_bytes())
    metric = result["scores"]["pooled"]["dice"]
    assert metric["mean"]["best_control"] == 0.61
    assert metric["mean"]["centerline_recall"] == centerline_dice
    assert metric["change_from_control"]["centerline_recall"] == pytest.approx(centerline_dice - 0.60)


def test_best_checkpoint_validation_preserves_final_validation(tmp_path, monkeypatch):
    import os
    from pathlib import Path

    monkeypatch.setattr(resenc_m, "RUN", tmp_path)
    monkeypatch.setenv("nnUNet_results", str(tmp_path / "results"))
    fold = resenc_m.fold_directory(resenc_m.TRAINER)
    fold.mkdir(parents=True)
    (fold / "checkpoint_final.pth").write_bytes(b"final")
    (fold / "checkpoint_best.pth").write_bytes(b"best")
    predictions = fold / "validation"
    predictions.mkdir()
    (predictions / "topcow_ct_004.nii.gz").write_bytes(b"final mask")

    def run(trainer, *flags):
        assert trainer == resenc_m.TRAINER
        assert flags == ("--val", "--val_best")
        isolated = Path(os.environ["nnUNet_results"]) / fold.relative_to(tmp_path / "results")
        assert isolated != fold
        assert os.path.samefile(isolated / "checkpoint_best.pth", fold / "checkpoint_best.pth")
        (isolated / "validation").mkdir()
        (isolated / "validation/topcow_ct_004.nii.gz").write_bytes(b"best mask")

    def evaluate(cache, masks, output):
        assert (masks / "topcow_ct_004.nii.gz").read_bytes() == b"best mask"
        output.mkdir()
        (output / "summary.json").write_text('{"complete": true}')

    monkeypatch.setattr(resenc_m, "train_fold", run)
    monkeypatch.setattr(resenc_m, "evaluate_fold", evaluate)
    assert resenc_m.evaluate_best_control("split", ["topcow_ct_004"]) == {"complete": True}
    assert os.environ["nnUNet_results"] == str(tmp_path / "results")
    assert (predictions / "topcow_ct_004.nii.gz").read_bytes() == b"final mask"


def test_tb56_prepare_and_pretrained_weights_flag(tmp_path, monkeypatch):
    pytest.importorskip("topbrain25_eval.constants")
    manifest = paired_manifest(tmp_path)
    groups = resenc_m.fold_cases(manifest)
    raw, pre = tmp_path / "raw", tmp_path / "pre"
    raw.mkdir()
    pre.mkdir()

    monkeypatch.setattr(resenc_m, "DATASET", "Dataset056_TB56Fold0")
    monkeypatch.setattr(resenc_m, "DATASET_ID", "56")
    monkeypatch.setattr(resenc_m, "RUN", tmp_path)

    def nn(command, *args):
        assert args[1] == "56"
        dataset = json.loads((raw / "dataset.json").read_text())
        assert set(dataset["labels"].values()) == set(range(57))

    monkeypatch.setattr(resenc_m, "nn", nn)
    resenc_m.prepare(manifest, "hash56", groups, raw, pre)

    ckpt = tmp_path / "uzh.pth"
    ckpt.write_bytes(b"weights")
    train_calls = []

    def fake_train(trainer, *flags):
        train_calls.append((trainer, flags))
        fold = resenc_m.fold_directory(trainer)
        (fold / "validation").mkdir(parents=True, exist_ok=True)
        (fold / "validation" / "topcow_ct_004.nii.gz").write_bytes(b"pred")

    monkeypatch.setattr(resenc_m, "train_fold", fake_train)
    monkeypatch.setattr(
        resenc_m,
        "publish_evaluation",
        lambda src, out, masks: {"pooled": {"metrics": {"dice": {"mean": 0.7}}}},
    )
    out = resenc_m.run_experiment("hash56", ["topcow_ct_004"], resenc_m.TRAINER, tmp_path / "out", pretrained_weights=ckpt)
    assert out["pooled"]["metrics"]["dice"]["mean"] == 0.7
    assert train_calls == [(resenc_m.TRAINER, ("-pretrained_weights", str(ckpt)))]


def test_pretrained_weights_must_share_the_scan_orientation(tmp_path):
    weights = tmp_path / "model/fold_4/checkpoint_final.pth"
    weights.parent.mkdir(parents=True)
    with pytest.raises(FileNotFoundError, match="plans.json"):
        resenc_m.check_pretrained_reader(weights)
    plans = tmp_path / "model/plans.json"
    plans.write_text('{"image_reader_writer": "NibabelIOWithReorient"}')
    with pytest.raises(ValueError, match="NibabelIOWithReorient"):
        resenc_m.check_pretrained_reader(weights)
    plans.write_text('{"image_reader_writer": "SimpleITKIO"}')
    resenc_m.check_pretrained_reader(weights)


@pytest.mark.parametrize("dataset_id, expected", [("56", [36, 0, 0, 49]), ("36", [36, 37, 48, 49])])
def test_published_tb56_masks_drop_classes_the_modality_never_labels(
    tmp_path, monkeypatch, dataset_id, expected,
):
    monkeypatch.setattr(resenc_m, "DATASET_ID", dataset_id)

    def evaluate(cache, predictions, evaluation):
        evaluation.mkdir()
        (evaluation / "summary.json").write_text("{}")

    monkeypatch.setattr(resenc_m, "evaluate_fold", evaluate)
    name = "topcow_mr_004.nii.gz"
    labels = np.array([36, 37, 48, 49], np.uint8).reshape(4, 1, 1)
    affine = np.diag([-0.4, -0.4, 0.6, 1])
    nib.save(nib.Nifti1Image(labels, affine), tmp_path / name)
    resenc_m.publish_evaluation(tmp_path, tmp_path / "out", {name})
    saved = nib.load(tmp_path / "out/predictions" / name)
    assert np.asarray(saved.dataobj).ravel().tolist() == expected
    assert np.allclose(saved.affine, affine)


def test_prepare_refuses_reader_change_and_non_lps_scans(tmp_path, monkeypatch):
    pytest.importorskip("topbrain25_eval.constants")
    manifest = paired_manifest(tmp_path)
    groups = resenc_m.fold_cases(manifest)
    raw, pre = tmp_path / "raw", tmp_path / "pre"
    raw.mkdir()
    pre.mkdir()
    monkeypatch.setattr(resenc_m, "nn", lambda *args: None)

    def save_scan(affine):
        nib.save(nib.Nifti1Image(np.zeros((2, 2, 2), np.int16), affine), tmp_path / "image.nii.gz")

    save_scan(np.eye(4))
    with pytest.raises(ValueError, match="LPS"):
        resenc_m.prepare(manifest, "hash", groups, raw, pre)
    save_scan(np.diag([-1, -1, 1, 1]))
    resenc_m.prepare(manifest, "hash", groups, raw, pre)
    assert json.loads((raw / "dataset.json").read_text())["overwrite_image_reader_writer"] == "SimpleITKIO"
    monkeypatch.setattr(resenc_m, "READER", "NibabelIOWithReorient")
    with pytest.raises(ValueError, match="--run-name"):
        resenc_m.prepare(manifest, "hash", groups, raw, pre)


def test_run_folder_refuses_a_different_experiment(tmp_path, monkeypatch):
    monkeypatch.setattr(resenc_m, "RUN", tmp_path)
    first, second = tmp_path / "a.pth", tmp_path / "b.pth"
    output = tmp_path / "out"
    resenc_m.check_experiment(output, resenc_m.TRAINER, first)
    resenc_m.check_experiment(output, resenc_m.TRAINER, first)
    for trainer, weights in [(resenc_m.TRAINER, second), (resenc_m.TRAINER, None),
                             (resenc_m.CENTERLINE_TRAINER, first)]:
        with pytest.raises(ValueError, match="--run-name"):
            resenc_m.check_experiment(output, trainer, weights)

    # Runs started before experiment.json existed can resume, but not take new weights.
    fold = resenc_m.fold_directory(resenc_m.TRAINER)
    fold.mkdir(parents=True)
    (fold / "checkpoint_latest.pth").touch()
    resenc_m.check_experiment(tmp_path, resenc_m.TRAINER, None)
    with pytest.raises(ValueError, match="--run-name"):
        resenc_m.check_experiment(tmp_path, resenc_m.TRAINER, first)


@pytest.mark.parametrize("name", ["", ".", "..", "../x", "a/b", "C:\\x"])
def test_run_name_must_be_a_plain_folder_name(name):
    with pytest.raises(argparse.ArgumentTypeError):
        resenc_m.run_name(name)


class TinyNetwork(torch.nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.decoder = torch.nn.Module()
        self.decoder.seg_layers = torch.nn.ModuleList(torch.nn.Conv3d(4, classes, 1) for _ in range(2))


def test_output_transfer_matches_classes_by_name(tmp_path):
    weights = tmp_path / "model/fold_4/checkpoint_final.pth"
    weights.parent.mkdir(parents=True)
    pretrained, network = TinyNetwork(3), TinyNetwork(4)
    torch.save({"network_weights": pretrained.state_dict()}, weights)
    source_labels = {"background": 0, "BA": 1, "Acom": 2}
    (tmp_path / "model/dataset.json").write_text(json.dumps({"labels": source_labels}))
    before = {key: value.clone() for key, value in network.state_dict().items()}

    labels = {"background": 0, "VoG": 1, "Acom": 2, "BA": 3}
    assert transfer_output_layers(network, labels, weights) == ["background", "Acom", "BA"]
    for key, value in network.state_dict().items():
        source = pretrained.state_dict()[key]
        assert torch.equal(value[[0, 2, 3]], source[[0, 2, 1]])
        assert torch.equal(value[1], before[key][1])
    assert transfer_output_layers(network, {"background": 0, "vessels": [1, 2]}, weights) == []
    with pytest.raises(ValueError, match="one row per class"):
        transfer_output_layers(network, {"background": 0, "BA": 1}, weights)


@pytest.mark.parametrize("flags, uses_project_entry", [(("-pretrained_weights", "x.pth"), True), (("--c",), False)])
def test_warm_start_runs_through_the_transfer_entry(monkeypatch, flags, uses_project_entry):
    commands = []
    monkeypatch.setenv("nnUNet_extTrainer", "")
    monkeypatch.setattr(resenc_m.subprocess, "run", lambda command, **kwargs: commands.append(command))
    resenc_m.train_fold("nnUNetTrainer_250epochs_NoMirroring", *flags)
    assert any("train_ta36.py" in str(part) for part in commands[0]) == uses_project_entry
    assert commands[0][-len(flags):] == list(flags)


def test_side_swap_mirrors_the_scan_and_exchanges_paired_labels():
    labels = {"background": 0, "BA": 1, "R-M1": 2, "L-M1": 3}
    image = torch.arange(5.).view(1, 1, 1, 5)
    segmentation = torch.tensor([-1, 0, 1, 2, 3], dtype=torch.int16).view(1, 1, 1, 5)
    swap = SwapSides(labels, probability=1)
    once = swap(image=image, segmentation=segmentation)
    assert once["image"].flatten().tolist() == [4, 3, 2, 1, 0]
    assert once["segmentation"].flatten().tolist() == [2, 3, 1, 0, -1]
    assert once["segmentation"].dtype == torch.int16
    twice = swap(**once)
    assert torch.equal(twice["image"], image) and torch.equal(twice["segmentation"], segmentation)
    unchanged = SwapSides(labels, probability=0)(image=image, segmentation=segmentation)
    assert torch.equal(unchanged["segmentation"], segmentation)


def test_resuming_a_side_swap_run_keeps_the_project_trainer(monkeypatch):
    commands = []
    monkeypatch.setenv("nnUNet_extTrainer", "")
    monkeypatch.setattr(resenc_m.subprocess, "run", lambda command, **kwargs: commands.append(command))
    resenc_m.train_fold("nnUNetTrainer_250epochs_SideSwap", "--c")
    assert "train_ta36.py" in str(commands[0][1]) and commands[0][-1] == "--c"
