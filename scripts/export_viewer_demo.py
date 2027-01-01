"""Write the scans and label maps of a few held-out patients for the static viewer demo."""

import argparse
import gzip
import json
from pathlib import Path

import nibabel as nib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data/fold0-tb56/manifest.json"
RUNS = {"container": ROOT / "runs/tb56-container", "resenc": ROOT / "runs/resenc-m-tb56-lps-fold0"}
PATIENTS = ("014", "024")
# Hounsfield range that keeps contrast-filled vessels visible. MRA has no fixed scale.
CT_RANGE = (-100, 700)


def to_8_bit(values, modality):
    low, high = CT_RANGE if modality == "ct" else np.percentile(values, (0.5, 99.9))
    return np.rint(np.clip((values - low) / (high - low), 0, 1) * 255).astype(np.uint8)


def save(data, source, target):
    """Keep only voxels and position, so no other header fields of the source are published."""
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(gzip.compress(nib.Nifti1Image(data, source.affine).to_bytes(), 9))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("site", type=Path, help="Built viewer folder, such as viewer/dist")
    args = parser.parse_args()
    if not (args.site / "index.html").is_file():
        raise FileNotFoundError(f"No built viewer in {args.site}. Run npm run build in viewer/ first.")
    manifest = json.loads(MANIFEST.read_bytes())
    cases = [c for c in manifest["cases"] if c["split"] == "validation" and c["id"].split("_")[-1] in PATIENTS]
    if len(cases) != 2 * len(PATIENTS):
        raise ValueError(f"Expected a CTA and an MRA validation scan for each of {PATIENTS}, found {len(cases)}")
    api = args.site / "api"
    for case in cases:
        name = f"{case['id']}.nii.gz"
        scan = nib.load(Path(manifest["dataset_root"]) / case["image"])
        save(to_8_bit(scan.get_fdata(dtype=np.float32), case["modality"]), scan, api / "image" / name)
        labels = {"reference": Path(manifest["dataset_root"]) / case["label"],
                  **{kind: run / "predictions" / name for kind, run in RUNS.items()}}
        for kind, path in labels.items():
            label = nib.load(path)
            save(np.asarray(label.dataobj).astype(np.uint8), label, api / kind / name)
    listing = [{"id": c["id"], "modality": c["modality"], "split": c["split"], **dict.fromkeys(RUNS, True)}
               for c in cases]
    (api / "cases.json").write_text(json.dumps(listing), encoding="utf-8")


if __name__ == "__main__":
    main()
