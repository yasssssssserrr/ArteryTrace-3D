from pathlib import Path

import numpy as np
import pytest
import SimpleITK as sitk

from scripts import infer_scan


def _make_fake_model(root: Path) -> Path:
    model_dir = root / "model"
    (model_dir / "fold_0").mkdir(parents=True)
    (model_dir / "dataset.json").write_text("{}", encoding="utf-8")
    (model_dir / "plans.json").write_text("{}", encoding="utf-8")
    (model_dir / "fold_0/checkpoint_latest.pth").write_bytes(b"weights")
    return model_dir


def test_default_output_path():
    assert infer_scan.default_output_path(Path("scans/case01.nii.gz")) == Path("scans/case01_arteries.nii.gz")
    assert infer_scan.default_output_path(Path("scans/case01.mha")) == Path("scans/case01_arteries.mha")


def test_infer_scan_preserves_geometry_and_validates_labels(tmp_path, monkeypatch):
    model_dir = _make_fake_model(tmp_path)
    scan_path = tmp_path / "sample.mha"
    arr = np.zeros((4, 5, 6), dtype=np.int16)
    img = sitk.GetImageFromArray(arr)
    img.SetSpacing((0.5, 0.5, 1.0))
    img.SetOrigin((10.0, -20.0, 30.0))
    sitk.WriteImage(img, str(scan_path))

    def fake_run(command, check):
        assert check is True
        in_dir = Path(command[command.index("-i") + 1])
        out_dir = Path(command[command.index("-o") + 1])
        staged = sitk.ReadImage(str(in_dir / "case_0000.nii.gz"))
        pred_arr = np.zeros(sitk.GetArrayFromImage(staged).shape, dtype=np.uint8)
        pred_arr[1, 2, 3] = 12
        pred = sitk.GetImageFromArray(pred_arr)
        pred.CopyInformation(staged)
        sitk.WriteImage(pred, str(out_dir / "case.nii.gz"))

    monkeypatch.setattr(infer_scan, "find_predict_command", lambda: "fake-nnunet")
    monkeypatch.setattr(infer_scan.subprocess, "run", fake_run)

    out_path = infer_scan.infer_scan(scan_path, model_dir=model_dir, device="cpu")
    assert out_path == tmp_path / "sample_arteries.mha"
    saved = sitk.ReadImage(str(out_path))
    assert saved.GetSize() == img.GetSize()
    assert saved.GetSpacing() == img.GetSpacing()
    assert saved.GetOrigin() == img.GetOrigin()
    saved_arr = sitk.GetArrayFromImage(saved)
    assert saved_arr.dtype == np.uint8
    assert int(saved_arr[1, 2, 3]) == 12


def test_infer_scan_rejects_bad_dimension_and_invalid_label(tmp_path, monkeypatch):
    model_dir = _make_fake_model(tmp_path)

    img_2d = tmp_path / "slice.mha"
    sitk.WriteImage(sitk.GetImageFromArray(np.zeros((8, 8), dtype=np.uint8)), str(img_2d))
    with pytest.raises(ValueError, match="3D scan"):
        infer_scan.infer_scan(img_2d, model_dir=model_dir, device="cpu")

    img_3d = tmp_path / "vol.nii.gz"
    sitk.WriteImage(sitk.GetImageFromArray(np.zeros((4, 4, 4), dtype=np.int16)), str(img_3d))

    def bad_label_run(command, check):
        out_dir = Path(command[command.index("-o") + 1])
        bad = np.full((4, 4, 4), 37, dtype=np.uint8)
        sitk.WriteImage(sitk.GetImageFromArray(bad), str(out_dir / "case.nii.gz"))

    monkeypatch.setattr(infer_scan, "find_predict_command", lambda: "fake-nnunet")
    monkeypatch.setattr(infer_scan.subprocess, "run", bad_label_run)
    with pytest.raises(RuntimeError, match="0..36"):
        infer_scan.infer_scan(img_3d, model_dir=model_dir, device="cpu")


def test_infer_scan_predicts_in_lps_and_restores_input_orientation(tmp_path, monkeypatch):
    model_dir = _make_fake_model(tmp_path)
    scan = np.zeros((4, 5, 6), dtype=np.int16)
    scan[1, 1, 2] = 7
    img = sitk.GetImageFromArray(scan)
    img.SetDirection((-1, 0, 0, 0, -1, 0, 0, 0, 1))  # RAS
    scan_path = tmp_path / "ras.nii.gz"
    sitk.WriteImage(img, str(scan_path))

    def fake_run(command, check):
        staged = sitk.ReadImage(str(Path(command[command.index("-i") + 1]) / "case_0000.nii.gz"))
        assert staged.GetDirection() == (1, 0, 0, 0, 1, 0, 0, 0, 1)
        out_dir = Path(command[command.index("-o") + 1])
        sitk.WriteImage(sitk.Cast(staged == 7, sitk.sitkUInt8), str(out_dir / "case.nii.gz"))

    monkeypatch.setattr(infer_scan, "find_predict_command", lambda: "fake-nnunet")
    monkeypatch.setattr(infer_scan.subprocess, "run", fake_run)
    saved = sitk.ReadImage(str(infer_scan.infer_scan(scan_path, model_dir=model_dir, device="cpu")))
    assert saved.GetDirection() == img.GetDirection()
    assert np.argwhere(sitk.GetArrayFromImage(saved)).tolist() == [[1, 1, 2]]


def test_local_model_uses_final_checkpoint_and_masks_tb56_by_modality(tmp_path, monkeypatch):
    model_dir = _make_fake_model(tmp_path)
    (model_dir / "fold_0/checkpoint_latest.pth").rename(model_dir / "fold_0/checkpoint_final.pth")
    scan_path = tmp_path / "scan.nii.gz"
    sitk.WriteImage(sitk.GetImageFromArray(np.zeros((1, 1, 4), dtype=np.int16)), str(scan_path))

    def fake_run(command, check):
        assert command[command.index("-chk") + 1] == "checkpoint_final.pth"
        labels = np.array([[[36, 37, 48, 49]]], dtype=np.uint8)
        out_dir = Path(command[command.index("-o") + 1])
        sitk.WriteImage(sitk.GetImageFromArray(labels), str(out_dir / "case.nii.gz"))

    monkeypatch.setattr(infer_scan, "find_predict_command", lambda: "fake-nnunet")
    monkeypatch.setattr(infer_scan.subprocess, "run", fake_run)
    with pytest.raises(ValueError, match="modality"):
        infer_scan.infer_scan(scan_path, model_dir=model_dir, device="cpu", max_label=56)
    for modality, expected in [("mr", [36, 0, 0, 49]), ("ct", [36, 37, 48, 0])]:
        out = infer_scan.infer_scan(
            scan_path, model_dir=model_dir, device="cpu", max_label=56, modality=modality
        )
        assert sitk.GetArrayFromImage(sitk.ReadImage(str(out))).ravel().tolist() == expected


def test_incomplete_custom_model_folder_is_never_downloaded_into(tmp_path):
    (tmp_path / "plans.json").write_text("mine", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="No complete model"):
        infer_scan.ensure_model(tmp_path)
    assert [path.name for path in tmp_path.iterdir()] == ["plans.json"]
