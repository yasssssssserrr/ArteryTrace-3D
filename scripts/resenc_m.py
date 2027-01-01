"""Train and score nnU-Net v2 ResEnc M on TB56 Fold 0."""

import argparse
import json
import os
import subprocess
from pathlib import Path

import nibabel as nib
from filelock import FileLock

from arterytrace.data import load_manifest, write_json
from arterytrace.evaluate import EVALUATOR_REVISION, evaluate_fold
from arterytrace.geometry import load_volume, mask_absent_vessels

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data/fold0-tb56"
RUN = ROOT / "runs/resenc-m-tb56-lps-fold0"
DATASET = "Dataset056_TB56Fold0"
DATASET_ID = "56"
PLANS = "nnUNetResEncUNetMPlans"
# Keeps the native LPS voxel order that the UZH pretrained weights were trained on.
READER = "SimpleITKIO"
TRAINER = "nnUNetTrainerNoMirroring"
NN_BIN = ROOT / ".venv-nnunet" / ("Scripts" if os.name == "nt" else "bin")


def fold_cases(manifest):
    patients = set(manifest["patient_folds"][0])
    groups = {"train": [], "validation": []}
    pairs = {}
    for case in manifest["cases"]:
        patient, modality = case["patient"], case["modality"]
        expected = "validation" if patient in patients else "train"
        if case["split"] != expected or case["id"] != f"topcow_{modality}_{patient}":
            raise ValueError(f"Inconsistent Fold 0 record: {case['id']}")
        pair = pairs.setdefault(patient, set())
        if modality in pair:
            raise ValueError(f"Duplicate modality for {patient}")
        pair.add(modality)
        groups[expected].append(case["id"])
    if not groups["train"] or not patients or not patients <= pairs.keys() or any(
        pair != {"ct", "mr"} for pair in pairs.values()
    ):
        raise ValueError("Fold 0 requires complete, disjoint CTA/MRA patient groups")
    return {key: sorted(ids) for key, ids in groups.items()}


def nn(command, *args):
    executable = NN_BIN / ("nnUNetv2_" + command + (".exe" if os.name == "nt" else ""))
    subprocess.run([executable, *args], cwd=ROOT, check=True)


def run_name(value):
    if value in ("", ".", "..") or any(character in value for character in '/\\:'):
        raise argparse.ArgumentTypeError("Use a plain folder name")
    return value


def check_pretrained_reader(weights):
    plans = weights.resolve().parents[1] / "plans.json"
    if not plans.is_file():
        raise FileNotFoundError(f"Cannot verify the scan orientation of the weights without {plans}")
    reader = json.loads(plans.read_bytes())["image_reader_writer"]
    if reader != READER:
        raise ValueError(f"{weights} was trained with {reader}, but this pipeline reads scans with {READER}")


def check_experiment(output, trainer, pretrained_weights):
    """Stop a run folder from silently resuming or reporting another experiment."""
    requested = {
        "trainer": trainer,
        "pretrained_weights": str(pretrained_weights.resolve()) if pretrained_weights else None,
    }
    record = output / "experiment.json"
    if record.is_file():
        if json.loads(record.read_bytes()) != requested:
            raise ValueError(f"{output} holds a different experiment. Choose a new --run-name.")
        return
    resumable = bool(checkpoint_flags(fold_directory(trainer)))
    if resumable or (output / "evaluation/summary.json").is_file():
        # Runs from before this record existed can only continue as they were.
        if pretrained_weights or not resumable:
            raise ValueError(f"{output} holds an unidentified experiment. Choose a new --run-name.")
        return
    output.mkdir(parents=True, exist_ok=True)
    write_json(record, requested)


def prepare(manifest, digest, groups, raw, pre):
    from topbrain25_eval.constants import MUL_CLASS_LABEL_MAP

    descriptor = {
        "channel_names": {"0": "angiography"},
        "labels": {("background" if k == "0" else v): int(k)
                   for k, v in MUL_CLASS_LABEL_MAP.items()},
        "file_ending": ".nii.gz",
        "overwrite_image_reader_writer": READER,
    }
    data = Path(manifest["dataset_root"])
    cases = {c["id"]: {"images": [str(data / c["image"])], "label": str(data / c["label"])}
             for c in manifest["cases"]}
    split = [{"train": groups["train"], "val": groups["validation"]}]
    stamp = pre / "fold0_manifest.sha256"
    if stamp.exists() and stamp.read_text().strip() != digest:
        raise ValueError("Manifest changed. Choose a new experiment directory.")
    if not stamp.exists() and (any(raw.iterdir()) or any(pre.iterdir())):
        raise ValueError("Refusing to reuse an unidentified nnU-Net dataset")
    if (raw / "dataset.json").is_file():
        cached = json.loads((raw / "dataset.json").read_bytes())["overwrite_image_reader_writer"]
        if cached != READER:
            raise ValueError(f"This folder was prepared with {cached}. Choose a new --run-name.")
    for case in manifest["cases"]:
        orientation = "".join(nib.aff2axcodes(load_volume(data / case["image"]).affine))
        if orientation != "LPS":
            raise ValueError(f"{case['id']} is {orientation}, but {READER} training expects LPS scans")
    stamp.write_text(digest)
    if (pre / "preprocessed.ok").exists():
        if json.loads((pre / "splits_final.json").read_bytes()) != split:
            raise ValueError("Prepared nnU-Net split changed")
        return
    if not (pre / f"{PLANS}.json").exists():
        train = {k: cases[k] for k in groups["train"]}
        write_json(raw / "dataset.json", dict(descriptor, dataset=train, numTraining=len(train)))
        nn("plan_and_preprocess", "-d", DATASET_ID, "-pl", "nnUNetPlannerResEncM",
           "-npfp", "1", "--no_pp")
    # nnU-Net's validator needs the held-out scans preprocessed with the frozen plan.
    full = dict(descriptor, dataset=cases, numTraining=len(cases))
    for folder in (raw, pre):
        write_json(folder / "dataset.json", full)
    write_json(pre / "splits_final.json", split)
    nn("preprocess", "-d", DATASET_ID, "-plans_name", PLANS, "-c", "3d_fullres", "-np", "1")
    (pre / "preprocessed.ok").touch()


def fold_directory(trainer):
    return RUN / "results" / DATASET / f"{trainer}__{PLANS}__3d_fullres" / "fold_0"


def train_fold(trainer, *flags):
    arguments = [DATASET_ID, "3d_fullres", "0", "-p", PLANS, "-tr", trainer, *flags]
    trainers = ROOT / "scripts" / "nnunet_trainers"
    os.environ["nnUNet_extTrainer"] = str(trainers)
    python = NN_BIN / ("python.exe" if os.name == "nt" else "python")
    subprocess.run([python, trainers / "train.py", *arguments], cwd=ROOT, check=True)


def checkpoint_flags(fold):
    if (fold / "checkpoint_final.pth").is_file():
        return ["--val"]
    if (fold / "checkpoint_latest.pth").is_file() or (fold / "checkpoint_best.pth").is_file():
        return ["--c"]
    return []


def existing_evaluation(output, digest, expected_masks):
    evaluation = output / "evaluation"
    summary_path = evaluation / "summary.json"
    if summary_path.is_file():
        summary = json.loads(summary_path.read_bytes())
        if (summary["manifest_sha256"] != digest
                or summary["evaluator_revision"] != EVALUATOR_REVISION
                or summary["pooled"]["cases"] != len(expected_masks)
                or not (evaluation / "metrics.json").is_file()
                or {path.name for path in (output / "predictions").iterdir()} != expected_masks):
            raise ValueError(f"Inconsistent official evaluation at {evaluation}")
        return summary
    return None


def publish_evaluation(source, output, expected_masks):
    predictions = output / "predictions"
    predictions.mkdir(parents=True, exist_ok=True)
    for filename in sorted(expected_masks):
        native = load_volume(source / filename)
        labels = mask_absent_vessels(native.get_fdata().astype("uint8"), filename.split("_")[1])
        nib.save(nib.Nifti1Image(labels, native.affine, native.header), predictions / filename)
    evaluation = output / "evaluation"
    evaluate_fold(CACHE, predictions, evaluation)
    return json.loads((evaluation / "summary.json").read_bytes())


def run_experiment(digest, validation, trainer, output, pretrained_weights=None):
    expected_masks = {f"{case}.nii.gz" for case in validation}
    print(f"Checking {trainer} artifacts", flush=True)
    check_experiment(output, trainer, pretrained_weights)
    finished = existing_evaluation(output, digest, expected_masks)
    if finished is not None:
        return finished

    fold = fold_directory(trainer)
    val = fold / "validation"
    if not (val / "summary.json").is_file():
        flags = checkpoint_flags(fold)
        if pretrained_weights is not None and not flags:
            flags = ["-pretrained_weights", str(pretrained_weights)]
        train_fold(trainer, *flags)
    return publish_evaluation(val, output, expected_masks)


def main():
    global RUN
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pretrained-weights", type=Path, default=None,
                        help="Optional nnU-Net checkpoint (.pth) to fine-tune from")
    parser.add_argument("--trainer", default=TRAINER,
                        help="nnU-Net trainer name (e.g. nnUNetTrainer_250epochs_NoMirroring)")
    parser.add_argument("--run-name", type=run_name, default=None,
                        help=f"Folder under runs/ for this experiment (default: {RUN.name})")
    args = parser.parse_args()
    if args.pretrained_weights is not None:
        if not args.pretrained_weights.is_file():
            raise FileNotFoundError(f"Pretrained weights not found: {args.pretrained_weights}")
        check_pretrained_reader(args.pretrained_weights)
    if args.run_name is not None:
        RUN = ROOT / "runs" / args.run_name
    RUN.mkdir(parents=True, exist_ok=True)
    with FileLock(RUN / "pipeline.lock", timeout=0):
        manifest, digest = load_manifest(CACHE)
        groups = fold_cases(manifest)
        validation = groups["validation"]
        for key, folder in (("nnUNet_raw", "raw"), ("nnUNet_preprocessed", "preprocessed"),
                            ("nnUNet_results", "results")):
            os.environ[key] = str(RUN / folder)
            (RUN / folder / DATASET).mkdir(parents=True, exist_ok=True)
        for key in ("nnUNet_def_n_proc", "nnUNet_n_proc_DA", "OMP_NUM_THREADS",
                    "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"):
            os.environ[key] = "1"
        os.environ["nnUNet_compile"] = "false"
        # A finished run only needs its scores, so its prepared scans may be deleted.
        if not (RUN / "evaluation/summary.json").is_file():
            prepare(manifest, digest, groups, RUN / "raw" / DATASET, RUN / "preprocessed" / DATASET)
        run_experiment(digest, validation, args.trainer, RUN, pretrained_weights=args.pretrained_weights)


if __name__ == "__main__":
    main()
