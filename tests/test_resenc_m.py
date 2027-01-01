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
        assert args[1] == "56"
        assert set(dataset["labels"].values()) == set(range(57))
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


def test_new_run_starts_from_the_pretrained_weights(tmp_path, monkeypatch):
    monkeypatch.setattr(resenc_m, "RUN", tmp_path)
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


def test_finished_run_reopens_without_its_prepared_scans(tmp_path, monkeypatch):
    for folder in ("evaluation", "predictions", f"raw/{resenc_m.DATASET}"):
        (tmp_path / folder).mkdir(parents=True)
    (tmp_path / f"raw/{resenc_m.DATASET}/dataset.json").write_text("{}")
    (tmp_path / "evaluation/metrics.json").write_text("{}")
    (tmp_path / "evaluation/summary.json").write_text(json.dumps({
        "manifest_sha256": "hash", "evaluator_revision": resenc_m.EVALUATOR_REVISION, "pooled": {"cases": 2}}))
    for modality in ("ct", "mr"):
        (tmp_path / f"predictions/topcow_{modality}_004.nii.gz").touch()
    resenc_m.write_json(tmp_path / "experiment.json", {"trainer": resenc_m.TRAINER, "pretrained_weights": None})
    monkeypatch.setattr(resenc_m, "RUN", tmp_path)
    monkeypatch.setattr(resenc_m, "load_manifest", lambda cache: (paired_manifest(tmp_path), "hash"))
    monkeypatch.setattr(resenc_m, "train_fold", lambda *args: pytest.fail("Training started"))
    monkeypatch.setattr(resenc_m.os, "environ", dict(resenc_m.os.environ))
    monkeypatch.setattr("sys.argv", ["resenc_m.py"])
    resenc_m.main()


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


def test_published_masks_drop_classes_the_modality_never_labels(tmp_path, monkeypatch):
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
    assert np.asarray(saved.dataobj).ravel().tolist() == [36, 0, 0, 49]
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
                             ("nnUNetTrainer_250epochs_SideSwap", first)]:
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


def test_training_always_runs_through_the_project_entry(monkeypatch):
    commands = []
    monkeypatch.setenv("nnUNet_extTrainer", "")
    monkeypatch.setattr(resenc_m.subprocess, "run", lambda command, **kwargs: commands.append(command))
    resenc_m.train_fold("nnUNetTrainer_250epochs_SideSwap", "--c")
    assert commands[0][1].name == "train.py" and commands[0][1].is_file() and commands[0][-1] == "--c"
