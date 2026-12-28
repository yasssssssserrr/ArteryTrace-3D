"""Train the stenosis grading model, or estimate its score on patients it has not seen."""

import argparse
import hashlib
import importlib.util
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import joblib
import nibabel as nib
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier

from arterytrace.stenosis import FEATURES, GRADES, SCORED_VESSELS, choose_grades, degrade, feature_vector
from arterytrace.stenosis import measure, report, to_rows

# Train on the expert masks and on two roughened copies of them.
FLAWS = {"expert": 0.0, "light": 0.4, "strong": 0.7}
TEST_FLAWS = {"flawed": 0.5}
# Chosen with patient-grouped cross-validation on roughened masks.
BOOST = (14, 14, 8)
BOOTSTRAPS = 1000


def modality(case):
    return "CTA" if "_ct_" in case else "MRA"


def patient(case):
    return case.rsplit("_", 1)[1]


def measure_file(path, strength):
    case = path.name.removesuffix(".nii.gz")
    image = nib.load(path)
    if nib.aff2axcodes(image.affine) != ("L", "P", "S"):
        raise ValueError(f"{path} is not in LPS orientation")
    labels = np.asarray(image.dataobj).astype(np.uint8)
    if strength:
        seed = int(hashlib.sha256(f"{case} {strength}".encode()).hexdigest()[:8], 16)
        labels = degrade(labels, strength, seed)
    return case, measure(labels, image.header.get_zooms()[:3], modality(case))


def measure_folder(folder, strength=0.0):
    paths = sorted(folder.glob("topcow_*.nii.gz"))
    if not paths:
        raise FileNotFoundError(f"No masks in {folder}")
    with ProcessPoolExecutor(3) as pool:
        return dict(pool.map(partial(measure_file, strength=strength), paths))


def true_grades(folder):
    result = {}
    for path in sorted(folder.glob("topcow_*.json")):
        truth, grades = json.loads(path.read_text()), {}
        for site in truth["stenoses"]:
            grades[site["vessel"]] = max(grades.get(site["vessel"], 0), GRADES.index(site["grade"]))
        result[path.stem] = {vessel: grades.get(vessel, 0) for vessel in SCORED_VESSELS[modality(path.stem)]
                             if vessel not in truth["missing"]}
    return result


def fit(sources, truth, cases):
    """`sources` holds measurements of the same cases on expert and roughened masks."""
    expert = sources["expert"]
    reference = {}
    for kind, vessels in SCORED_VESSELS.items():
        for vessel in vessels:
            name = vessel[2:] if vessel[:2] in ("R-", "L-") else vessel
            healthy = [feature_vector(expert[case][other]) for case in cases if modality(case) == kind
                       for other in {vessel, f"R-{name}", f"L-{name}"} & set(vessels)
                       if expert[case][other] and truth[case].get(other) == 0]
            reference[kind, vessel] = np.median(healthy, axis=0) if healthy else np.zeros(len(FEATURES))
    rows, grades = [], []
    for measured in sources.values():
        for case in cases:
            known = {vessel: found for vessel, found in measured[case].items() if vessel in truth[case]}
            names, features = to_rows(known, modality(case), reference)
            rows.append(features)
            grades.extend(truth[case][name] for name in names)
    forest = ExtraTreesClassifier(200, min_samples_leaf=9, random_state=0)
    forest.fit(np.concatenate(rows), grades)
    if list(forest.classes_) != list(range(len(GRADES))):
        raise ValueError("The training patients do not cover every grade")
    return {"reference": reference, "forest": forest, "boost": BOOST}


def predict_unseen(sources, truth, tests):
    """Grade every case with a model trained on the other patients."""
    results = {name: {} for name in tests}
    for held_out in sorted({patient(case) for case in truth}):
        model = fit(sources, truth, [case for case in truth if patient(case) != held_out])
        for name, measured in tests.items():
            for case in measured:
                if patient(case) == held_out:
                    names, rows = to_rows(measured[case], modality(case), model["reference"])
                    grades = choose_grades(model["forest"].predict_proba(rows), BOOST)
                    results[name][case] = report(measured[case], dict(zip(names, grades)))
    return results


def load_metrics(path):
    spec = importlib.util.spec_from_file_location("stenosis_metrics", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def compare(metrics, answers, results):
    """Score the model and the "missing vessels only" answer, with a 95% interval of the gain over patients."""
    def graded(found):
        return {case: metrics.evaluate_case(found[case], answers[case], case_id=case, modality=modality(case),
                                            gt_filename=f"{case}.json") for case in sorted(found)}

    model = graded(results)
    simple = graded({case: {"missing": found["missing"]} for case, found in results.items()})
    patients = sorted({patient(case) for case in results})
    random, gains = np.random.default_rng(0), []
    for _ in range(BOOTSTRAPS):
        cases = [case for chosen in random.choice(patients, len(patients)) for case in model if patient(case) == chosen]
        ours, theirs = (metrics.aggregate([scored[case] for case in cases]) for scored in (model, simple))
        gains.append([ours[key] - theirs[key] for key in ("balanced_accuracy", "balanced_mae")])
    low, high = np.percentile(gains, [2.5, 97.5], axis=0).round(3).tolist()
    return {"model": metrics.aggregate(list(model.values())), "only_missing": metrics.aggregate(list(simple.values())),
            "gain_95_percent": {"balanced_accuracy": [low[0], high[0]], "balanced_mae": [low[1], high[1]]}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train", help="Write the model file for the container")
    training.add_argument("--output", type=Path, required=True)
    scoring = commands.add_parser("evaluate", help="Score unseen patients with the official metrics")
    scoring.add_argument("--metrics", type=Path, required=True, help="The organizers' stenosis_metrics.py")
    scoring.add_argument("--predictions", type=Path, nargs="*", default=[], help="Folders with predicted masks")
    scoring.add_argument("--output", type=Path, required=True)
    for command in commands.choices.values():
        command.add_argument("--data", type=Path, required=True, help="TB56 release folder")
    args = parser.parse_args()

    truth = true_grades(args.data / "stenosis")
    masks = args.data / "labelsTr_TB56"
    sources = {name: measure_folder(masks, strength) for name, strength in FLAWS.items()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.command == "train":
        joblib.dump(fit(sources, truth, list(truth)), args.output, compress=3)
        print(f"Trained on {len(truth)} scans: {args.output}")
        return

    metrics = load_metrics(args.metrics)
    answers = {case: json.loads((args.data / "stenosis" / f"{case}.json").read_text()) for case in truth}
    tests = {"expert": sources["expert"]}
    tests |= {name: measure_folder(masks, strength) for name, strength in TEST_FLAWS.items()}
    tests |= {folder.parent.name: measure_folder(folder) for folder in args.predictions}
    summary = {}
    for name, results in predict_unseen(sources, truth, tests).items():
        summary[name] = compare(metrics, answers, results)
        print(name, len(results), "scans", *(
            f"{kind}: accuracy {found['balanced_accuracy']:.3f}, error {found['balanced_mae']:.3f}"
            for kind, found in summary[name].items() if kind != "gain_95_percent"),
            f"95% of the gain: {summary[name]['gain_95_percent']}", sep=" | ")
    args.output.write_text(json.dumps(summary) + "\n")


if __name__ == "__main__":
    main()
