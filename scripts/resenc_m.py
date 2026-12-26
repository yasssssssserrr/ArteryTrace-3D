"""Fold 0 comparison using the upstream nnU-Net v2 ResEnc M pipeline."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import nibabel as nib
from filelock import FileLock

from coordmednext_ta36.data import load_manifest, write_json
from coordmednext_ta36.evaluate import EVALUATOR_REVISION, evaluate_fold
from coordmednext_ta36.geometry import load_volume, mask_absent_vessels

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data/fold0"
RUN = ROOT / "runs/resenc-m-fold0"
DATASET = "Dataset036_TA36Fold0"
DATASET_ID = "36"
TRACK_SETTINGS = {
    "ta36": (ROOT / "data/fold0", ROOT / "runs/resenc-m-fold0", "Dataset036_TA36Fold0", "36"),
    "tb56": (ROOT / "data/fold0-tb56", ROOT / "runs/resenc-m-tb56-lps-fold0", "Dataset056_TB56Fold0", "56"),
}
PLANS = "nnUNetResEncUNetMPlans"
# Keeps the native LPS voxel order that the UZH pretrained weights were trained on.
READER = "SimpleITKIO"
TRAINER = "nnUNetTrainerNoMirroring"
CENTERLINE_TRAINER = "nnUNetTrainerTA36CenterlineRecall"
BINARY_TRAINER = "nnUNetTrainerTA36BinaryVessels"
INITIALIZED_TRAINER = "nnUNetTrainerTA36VesselInitialized"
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


def snapshot(name, manifest_hash, validation):
    source = ROOT / "runs" / name
    target = ROOT / "runs/baselines" / name
    names = {f"{i}.nii.gz" for i in validation}
    summary = json.loads((source / "evaluation/summary.json").read_bytes())
    if summary["manifest_sha256"] != manifest_hash or {
        p.name for p in (source / "predictions").iterdir()
    } != names:
        raise ValueError(f"{name} does not match the Fold 0 manifest")
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if (target / "evaluation/summary.json").read_bytes() != (
            source / "evaluation/summary.json"
        ).read_bytes():
            raise ValueError(f"A different baseline already exists at {target}")
        return
    with TemporaryDirectory(dir=target.parent) as temp:
        stage = Path(temp) / name
        shutil.copytree(source / "evaluation", stage / "evaluation")
        shutil.copytree(source / "predictions", stage / "predictions")
        for filename in ("last.pt", "run.json"):
            shutil.copy2(source / filename, stage / filename)
        shutil.copy2(CACHE / "manifest.json", stage)
        write_json(stage / "sha256.json", {
            p.relative_to(stage).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in stage.rglob("*") if p.is_file()
        })
        stage.rename(target)
    print(f"Archived {target}", flush=True)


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

    max_label = 56 if DATASET_ID == "56" else 36
    descriptor = {
        "channel_names": {"0": "angiography"},
        "labels": {("background" if k == "0" else v): int(k)
                   for k, v in MUL_CLASS_LABEL_MAP.items()
                   if int(k) <= max_label},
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


def wait_for_balanced():
    status_file = ROOT / "runs/fold0-balanced-status.json"
    print("Waiting for the balanced baseline's official evaluation", flush=True)
    while True:
        state = json.loads(status_file.read_bytes())
        if state["phase"] == "complete":
            return
        if state["phase"] == "failed":
            raise RuntimeError(f"Balanced baseline failed: {state}")
        time.sleep(30)


def fold_directory(trainer):
    return RUN / "results" / DATASET / f"{trainer}__{PLANS}__3d_fullres" / "fold_0"


def train_fold(trainer, *flags):
    arguments = [DATASET_ID, "3d_fullres", "0", "-p", PLANS, "-tr", trainer, *flags]
    stock_trainer = trainer in (TRAINER, "nnUNetTrainer_250epochs_NoMirroring")
    if stock_trainer and "-pretrained_weights" not in flags:
        nn("train", *arguments)
    else:
        trainers = ROOT / "scripts" / "nnunet_trainers"
        os.environ["nnUNet_extTrainer"] = str(trainers)
        python = NN_BIN / ("python.exe" if os.name == "nt" else "python")
        subprocess.run([python, trainers / "train_ta36.py", *arguments],
                       cwd=ROOT, check=True)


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
        if DATASET_ID == "56":
            native = load_volume(source / filename)
            labels = mask_absent_vessels(native.get_fdata().astype("uint8"), filename.split("_")[1])
            nib.save(nib.Nifti1Image(labels, native.affine, native.header), predictions / filename)
        else:
            shutil.copy2(source / filename, predictions)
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
        elif trainer == INITIALIZED_TRAINER and not flags:
            binary_fold = fold_directory(BINARY_TRAINER)
            pretrained = binary_fold / "checkpoint_final.pth"
            if not pretrained.is_file():
                train_fold(BINARY_TRAINER, *checkpoint_flags(binary_fold))
            if not pretrained.is_file():
                raise RuntimeError(f"No completed binary checkpoint at {pretrained}")
            flags = ["-pretrained_weights", str(pretrained)]
        train_fold(trainer, *flags)
    return publish_evaluation(val, output, expected_masks)


def evaluate_best_control(digest, validation):
    output = RUN / "best-control"
    expected_masks = {f"{case}.nii.gz" for case in validation}
    finished = existing_evaluation(output, digest, expected_masks)
    if finished is not None:
        return finished
    original = fold_directory(TRAINER)
    results_root = os.environ["nnUNet_results"]
    relative_fold = original.relative_to(results_root)
    # nnU-Net writes best and final predictions to the same validation path.
    with TemporaryDirectory(prefix="best-control-", dir=RUN) as temporary:
        isolated = Path(temporary) / relative_fold
        isolated.mkdir(parents=True)
        for name in ("checkpoint_final.pth", "checkpoint_best.pth"):
            os.link(original / name, isolated / name)
        os.environ["nnUNet_results"] = temporary
        try:
            train_fold(TRAINER, "--val", "--val_best")
        finally:
            os.environ["nnUNet_results"] = results_root
        return publish_evaluation(isolated / "validation", output, expected_masks)


def compare_experiments(digest, validation, extend):
    results = {"control": run_experiment(digest, validation, TRAINER, RUN)}
    if extend:
        results["best_control"] = evaluate_best_control(digest, validation)
    results["centerline_recall"] = run_experiment(
        digest, validation, CENTERLINE_TRAINER, RUN / "centerline-recall"
    )

    def save_comparison():
        scores = {group: {} for group in ("pooled", "ct", "mr")}
        for group in scores:
            for metric, stat in results["control"][group]["metrics"].items():
                means = {name: result[group]["metrics"][metric]["mean"]
                         for name, result in results.items()}
                base = stat["mean"]
                scores[group][metric] = {
                    "mean": means,
                    "change_from_control": {
                        name: value - base if base is not None and value is not None else None
                        for name, value in means.items() if name != "control"
                    },
                }
        write_json(RUN / "comparison.json", {
            "manifest_sha256": digest,
            "evaluator_revision": EVALUATOR_REVISION,
            "scores": scores,
        })

    save_comparison()
    # Published TA36 scores guide the next local experiment, not challenge ranking claims.
    reached_reference = any(
        result["pooled"]["metrics"]["dice"]["mean"] >= 0.763
        and result["pooled"]["metrics"]["cldice"]["mean"] >= 0.834
        for result in results.values()
    )
    if extend and not reached_reference:
        results["vessel_initialization"] = run_experiment(
            digest, validation, INITIALIZED_TRAINER, RUN / "vessel-initialization"
        )
        save_comparison()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--track", choices=("ta36", "tb56"), default="ta36",
                        help="TopBrain track to prepare/train (ta36=37 classes, tb56=57 classes)")
    parser.add_argument("--pretrained-weights", type=Path, default=None,
                        help="Optional nnU-Net checkpoint (.pth) to fine-tune from")
    parser.add_argument("--trainer", default=TRAINER,
                        help="nnU-Net trainer name (e.g. nnUNetTrainer_250epochs_NoMirroring)")
    parser.add_argument("--run-name", type=run_name, default=None,
                        help="Folder under runs/ for this experiment (default: the track's folder)")
    parser.add_argument("--after-balanced", action="store_true",
                        help="Archive the active balanced run before starting GPU training")
    experiments = parser.add_mutually_exclusive_group()
    experiments.add_argument("--centerline-recall", action="store_true",
                             help="Run the separate TA36 centerline recall experiment")
    experiments.add_argument("--vessel-initialization", action="store_true",
                             help="Pretrain on binary vessels, then transfer to the TA36 model")
    experiments.add_argument("--compare", action="store_true",
                             help="Run or reuse the control, then run and compare centerline recall")
    experiments.add_argument("--campaign", action="store_true",
                             help="Compare both runs and add vessel initialization if below the reference")
    args = parser.parse_args()
    if args.pretrained_weights is not None and not args.pretrained_weights.is_file():
        raise FileNotFoundError(f"Pretrained weights not found: {args.pretrained_weights}")
    if args.pretrained_weights is not None:
        if args.compare or args.campaign or args.centerline_recall or args.vessel_initialization:
            parser.error("--pretrained-weights applies only to a plain --trainer run")
        check_pretrained_reader(args.pretrained_weights)
    global CACHE, RUN, DATASET, DATASET_ID
    CACHE, RUN, DATASET, DATASET_ID = TRACK_SETTINGS[args.track]
    if args.run_name is not None:
        RUN = ROOT / "runs" / args.run_name
    RUN.mkdir(parents=True, exist_ok=True)
    compare = args.compare or args.campaign
    if compare:
        print("Waiting for exclusive access to the ResEnc M pipeline", flush=True)
    with FileLock(RUN / "pipeline.lock", timeout=-1 if compare else 0):
        manifest, digest = load_manifest(CACHE)
        groups = fold_cases(manifest)
        validation = groups["validation"]
        if (ROOT / "runs/fold0/evaluation/summary.json").is_file():
            snapshot("fold0", digest, validation)
        for key, folder in (("nnUNet_raw", "raw"), ("nnUNet_preprocessed", "preprocessed"),
                            ("nnUNet_results", "results")):
            os.environ[key] = str(RUN / folder)
            (RUN / folder / DATASET).mkdir(parents=True, exist_ok=True)
        for key in ("nnUNet_def_n_proc", "nnUNet_n_proc_DA", "OMP_NUM_THREADS",
                    "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"):
            os.environ[key] = "1"
        os.environ["nnUNet_compile"] = "false"
        prepare(manifest, digest, groups, RUN / "raw" / DATASET, RUN / "preprocessed" / DATASET)
        if args.after_balanced:
            wait_for_balanced()
        if (ROOT / "runs/fold0-balanced/evaluation/summary.json").is_file():
            snapshot("fold0-balanced", digest, validation)
        if compare:
            compare_experiments(digest, validation, extend=args.campaign)
        elif args.centerline_recall:
            run_experiment(digest, validation, CENTERLINE_TRAINER, RUN / "centerline-recall")
        elif args.vessel_initialization:
            run_experiment(digest, validation, INITIALIZED_TRAINER, RUN / "vessel-initialization")
        else:
            run_experiment(digest, validation, args.trainer, RUN, pretrained_weights=args.pretrained_weights)


if __name__ == "__main__":
    main()
