import json

import pytest

from scripts import resenc_m


def paired_manifest(tmp_path):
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
