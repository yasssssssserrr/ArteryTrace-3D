# ArteryTrace-3D

**ArteryTrace-3D turns a 3D CT or MR angiogram into a color-coded map of the brain’s arteries.** The model distinguishes 36 artery classes, and a browser viewer shows the predicted map in 3D or overlaid on the original scan. This is an independent research project for the TopBrain 2026 TA36 track and is not for clinical use.

## See it in action

![Rotating 3D artery map predicted by the released model on a held-out MR angiogram](docs/images/arterytrace-3d-demo.webp)

*Rotating 3D view of the released model’s prediction on a held-out MR angiogram (`topcow_mr_014`). Each color identifies a predicted artery class.*

<details>
<summary>See the artery labels overlaid on the original scan</summary>

![Predicted artery labels overlaid on axial, coronal, and sagittal slices of the same MR angiogram](docs/images/arterytrace-slice-demo.webp)

</details>

Example from the [TopBrain Challenge Data Release](https://doi.org/10.5281/zenodo.21972006), published by the TopBrain Challenge Organizers (these demo images follow the dataset's non-commercial terms, not the repo's MIT license).

## Current result

The strongest local Fold 0 result is from **nnU-Net v2.8.1 ResEnc M**. It was trained from scratch on 40 scans from 20 patients and evaluated on 10 scans from five held-out patients (each patient contributes one CTA and one MRA).

| Model | Dice | clDice | Small-vessel F1 |
|---|---:|---:|---:|
| nnU-Net ResEnc M, released checkpoint | **0.6877** | **0.7547** | 0.5854 |

These are local validation results, not hidden-test or leaderboard results. See [all Fold 0 metrics and challenge comparisons](docs/ta36-results.md) for per-modality scores, other experiments, and the reported challenge entries.

The evaluated checkpoint is published on [Hugging Face](https://huggingface.co/Lopinx2/arterytrace-3d-resencm-ta36). The repository includes a Grand Challenge Docker inference adapter and packaging scripts, kept for local container inference and reproducibility; **TopBrain 2026 closed before a submission was made.** See the [container guide](submission/topbrain-ta36/README.md).

## Inference overview

```mermaid
flowchart LR
    A[CTA or MRA volume] --> B[Canonical orientation and scan normalization]
    B --> C[nnU-Net ResEnc M]
    C --> D[37 output labels: background plus 36 arteries]
    D --> E[Restore prediction to the input scan grid]
```

The repository also contains the earlier **CoordMedNeXt** experiment. It conditions 3D image patches on their location in the scan and uses large-kernel residual blocks to model vessel context. The nnU-Net ResEnc M run performed better on this Fold 0 split, so it is the released model. Details are in [the experiment report](docs/ta36-experiments.md).

## Reproduce the Fold 0 pipeline

### Environment and data

Use Python 3.10. Install `uv`, then create the main environment and install PyTorch:

```powershell
uv python install 3.10
uv venv --python 3.10 .venv
uv pip install --python .venv/Scripts/python.exe --index-url https://download.pytorch.org/whl/cu128 torch==2.8.0
uv pip install --python .venv/Scripts/python.exe -e ".[test]"
git clone https://github.com/CoWBenchmark/TopBrain_Eval_Metrics.git data/vendor/TopBrain_Eval_Metrics
git -C data/vendor/TopBrain_Eval_Metrics checkout --detach 7d02e250d22330d3a9fe2408b86f1a3a271d3217
uv pip install --python .venv/Scripts/python.exe -e data/vendor/TopBrain_Eval_Metrics
. .\.venv\Scripts\Activate.ps1
```

Download the [TopBrain data release](https://zenodo.org/records/21972006) and extract it under `data/`. The directory passed to `--data` must contain `imagesTr_topbrain/` and `labelsTr_topbrain_v2_topaneu36class/`. The release has 25 paired CTA/MRA patients. Keep both modalities from each patient in the same split.

### Prepare, train, predict, and evaluate

Run from the repository root in the `.venv` environment:

```powershell
ta36 prepare --data data/TopBrain_Data_Release_Batches1n2nTA36_081726 --cache data/fold0
ta36 train --cache data/fold0 --run runs/fold0 --device cuda
ta36 predict --cache data/fold0 --checkpoint runs/fold0/last.pt --output runs/fold0/predictions --device cuda
ta36 evaluate --cache data/fold0 --predictions runs/fold0/predictions --output runs/fold0/evaluation
```

Fold 0 uses 20 patients for training and five held-out patients for validation. The pinned [official evaluator](https://github.com/CoWBenchmark/TopBrain_Eval_Metrics/tree/7d02e250d22330d3a9fe2408b86f1a3a271d3217) scores restored native-grid predictions. `last.pt` contains training state and can resume with `--resume`; the Hugging Face inference checkpoint is a separate export and cannot resume training.

The ResEnc M launcher uses a separate environment so nnU-Net dependencies do not alter the evaluator environment. On Windows, create it and install the pinned packages with:

```powershell
uv venv --python 3.10 .venv-nnunet
uv pip install --python .venv-nnunet/Scripts/python.exe --index-url https://download.pytorch.org/whl/cu128 "torch==2.8.0"
uv pip install --python .venv-nnunet/Scripts/python.exe nnunetv2==2.8.1 "torch==2.8.0+cu128"
.venv/Scripts/python.exe -u scripts/resenc_m.py
```

The launcher expects the prepared Fold 0 cache at `data/fold0` and uses `runs/resenc-m-fold0`. See [`scripts/resenc_m.py`](scripts/resenc_m.py) for controlled experiments and [TA36 results](docs/ta36-results.md) for measured outcomes.

## Repository map

| Path | Contents |
|---|---|
| `src/coordmednext_ta36/` | Preprocessing, CoordMedNeXt model, training, inference, and evaluation CLI |
| `configs/` | Fold 0 and class-balanced experiment settings |
| `scripts/` | nnU-Net ResEnc M launcher and controlled follow-up experiments |
| `docs/` | Results, experiment notes, and model release instructions |
| `viewer/` | Local browser-based scan and label viewer |
| `submission/topbrain-ta36/` | Grand Challenge adapter, smoke tests, and packaging scripts |
| `tests/` | Small tests for splitting, coordinates, inference geometry, and metrics |

Prepared data, run outputs, checkpoints, model packages, and container archives are excluded from Git. Follow the [submission guide](submission/topbrain-ta36/README.md) to rebuild the local package. Use the local viewer with Node.js via `cd viewer`, `npm.cmd install`, and `npm.cmd run dev` on Windows.

## Scope and attribution

This work uses one patient-grouped fold and does not establish performance across all patients or on the hidden challenge set. The challenge leaders' results in the report use the official hidden set and must not be directly compared with this local Fold 0 score.

The [dataset release](https://zenodo.org/records/21972006) requires attribution and permission from the data owner for commercial use. See [`LICENSE`](LICENSE) for code terms and cite the [TopBrain report](https://doi.org/10.64898/2026.05.28.26354312) when using the data or model.
