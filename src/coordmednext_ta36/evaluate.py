import json
import math
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from .config import NUM_CLASSES
from .data import load_manifest, write_json
from .geometry import label_array, load_volume, require_same_grid

EVALUATOR_REVISION = "4015ea5ec5103fc152f47fd29fd813d1fc0ea11e"
SCORE_COLUMNS = {
    "dice": "Dice_ClsAvgDice",
    "cldice": "clDice_ClsAvgclDice",
    "component_error": "B0err_ClsAvgB0err",
    "hd95_mm": "HD95_ClsAvgHD95",
    "invalid_neighbors": "NbErr_ClsAvgNbErr",
    "foreground_contamination_ratio": "FGC_ratio_after_thresh",
    "foreground_contamination_sources": "FGC_sources_after_thresh",
    "undersegmentation_ratio": "UnderSeg_ratio_after_thresh",
    "undersegmented_classes": "UnderSeg_prevalence_after_thresh",  # Fraction of foreground classes.
    "background_contamination_voxels": "BGC_voxels",
    "background_contamination_sources": "BGC_sources",
}


def require_evaluator_revision(package: Path) -> None:
    result = subprocess.run(
        ["git", "-C", str(package.parent), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
    )
    found = result.stdout.strip()
    if result.returncode or found != EVALUATOR_REVISION:
        raise RuntimeError(
            f"Expected TopBrain_Eval_Metrics at {EVALUATOR_REVISION}, found "
            f"{found or result.stderr.strip()}. Check out that revision as described in README.md"
        )


def evaluate_fold(cache: Path, predictions: Path, output: Path) -> None:
    try:
        from pandas import DataFrame
        from topbrain25_eval.aggregate.aggregate_all_detection_dicts import (
            aggregate_all_detection_dicts,
        )
        from topbrain25_eval.base_algorithm import is_docker
        from topbrain25_eval.evaluation import TopBrainEvaluation
        from topbrain25_eval.metrics import cls_avg_invalid_neighbors
    except ImportError as error:
        raise RuntimeError(
            "Install the pinned official evaluator from source as described in README.md"
        ) from error

    require_evaluator_revision(Path(cls_avg_invalid_neighbors.__file__).resolve().parents[1])
    manifest, manifest_hash = load_manifest(cache)
    track = manifest.get("track", "ta36")
    num_classes = manifest.get("num_classes", NUM_CLASSES)
    neighbor_filename = (
        "valid_neighbors_tb56.json" if track == "tb56" else "valid_neighbors_ta36.json"
    )
    neighbor_map = Path(cls_avg_invalid_neighbors.__file__).with_name(neighbor_filename)
    if not neighbor_map.is_file():
        raise RuntimeError(
            f"The evaluator omits {neighbor_filename} for track {track}. "
            "Install the matching TopBrain_Eval_Metrics checkout in editable mode."
        )

    if is_docker():
        raise RuntimeError(
            "The official evaluator switches to Grand Challenge paths in Docker. Run local scoring in a host Python environment."
        )
    if hasattr(sys.stdout, "reconfigure"):
        # Upstream prints a Unicode directory tree, also when stdout is redirected.
        sys.stdout.reconfigure(errors="backslashreplace")

    validation = [case for case in manifest["cases"] if case["split"] == "validation"]
    by_name = {f"{case['id']}.nii.gz": case for case in validation}
    found = {path.name for path in predictions.iterdir()}
    if found != set(by_name):
        raise ValueError(
            f"Prediction files must match Fold 0 exactly. Missing {sorted(set(by_name) - found)}, "
            f"extra {sorted(found - set(by_name))}"
        )
    if output.resolve().is_relative_to(predictions.resolve()):
        raise ValueError("Keep evaluation output outside the predictions directory")
    output.mkdir(parents=True, exist_ok=True)
    root = Path(manifest["dataset_root"])

    with TemporaryDirectory(prefix=f"{track}-eval-", dir=output) as temporary:
        staging = Path(temporary)
        ground_truth = staging / "ground-truth"
        ground_truth.mkdir()
        for name, case in by_name.items():
            native = load_volume(root / case["label"])
            predicted = load_volume(predictions / name)
            require_same_grid(native, predicted, name)
            label_array(predicted, name, num_classes=num_classes)
            # The official evaluator pairs independently sorted paths.
            shutil.copyfile(root / case["label"], ground_truth / name)

        evaluator = TopBrainEvaluation(
            expected_num_cases=len(validation),
            # evalutils hashes image bytes with a process-local Python hash seed.
            num_workers=1,
            predictions_path=predictions.resolve(),
            ground_truth_path=ground_truth,
            output_path=staging,
        )
        evaluator.evaluate()
        metrics_path = staging / "metrics.json"
        raw = json.loads(metrics_path.read_text(encoding="utf-8"))
        frame = DataFrame(raw["case"])
        modality = frame["gt_fname"].map(
            {name: case["modality"] for name, case in by_name.items()}
        )
        summary = {
            "fold": manifest["fold"],
            "evaluator_revision": EVALUATOR_REVISION,
            "manifest_sha256": manifest_hash,
        }
        for group in ("pooled", "ct", "mr"):
            subset = frame if group == "pooled" else frame[modality == group]
            scores = {
                name: evaluator.aggregate_series(series=subset[column])
                for name, column in SCORE_COLUMNS.items()
            }
            detections = aggregate_all_detection_dicts(subset["all_detection_dicts"])
            scores["side_road_f1"] = detections["f1_score"]
            summary[group] = {
                "cases": len(subset),
                "metrics": {
                    name: {
                        key: value if math.isfinite(value) else None
                        for key, value in stats.items()
                    }
                    for name, stats in scores.items()
                },
            }
        metrics_path.replace(output / "metrics.json")
        write_json(output / "summary.json", summary)
    print(f"Official metrics written to {output / 'metrics.json'}", flush=True)
