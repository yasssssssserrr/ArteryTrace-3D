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

The evaluated TA36 checkpoint is published on [Hugging Face](https://huggingface.co/Lopinx2/arterytrace-3d-resencm-ta36). The repository includes a Grand Challenge Docker inference adapter and packaging scripts, kept for local container inference and reproducibility; **the TA36 track closed before a submission was made.** See the [container guide](submission/topbrain-ta36/README.md).

### TB56: veins and external carotids

The newer TB56 track has 56 vessel classes. Our [TB56 container](submission/topbrain-tb56/README.md) combines the organizers' published UZH models for the 36 arteries with our own fine-tuned model for the veins and external carotids. It passed Grand Challenge's validation phase on 27 December 2026: all six scans ran within the time limit, with a mean Dice of 0.911. Those scans come from the public training set, so this is a technical check and not a measure of performance on new patients. See [TB56 results](docs/tb56-results.md).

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
git -C data/vendor/TopBrain_Eval_Metrics checkout --detach 4015ea5ec5103fc152f47fd29fd813d1fc0ea11e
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

Fold 0 uses 20 patients for training and five held-out patients for validation. The pinned [official evaluator](https://github.com/CoWBenchmark/TopBrain_Eval_Metrics/tree/4015ea5ec5103fc152f47fd29fd813d1fc0ea11e) scores restored native-grid predictions, and evaluation stops if a different revision is checked out. The published TA36 table used the earlier revision `7d02e25`. The current one adds TB56 and changes the small-vessel classes and neighbor map, so new scores are not directly comparable with that table. `last.pt` contains training state and can resume with `--resume`; the Hugging Face inference checkpoint is a separate export and cannot resume training.

The ResEnc M launcher uses a separate environment so nnU-Net dependencies do not alter the evaluator environment. On Windows, create it and install the pinned packages with:

```powershell
uv venv --python 3.10 .venv-nnunet
uv pip install --python .venv-nnunet/Scripts/python.exe --index-url https://download.pytorch.org/whl/cu128 "torch==2.8.0"
uv pip install --python .venv-nnunet/Scripts/python.exe nnunetv2==2.8.1 "torch==2.8.0+cu128"
.venv/Scripts/python.exe -u scripts/resenc_m.py
```

The launcher expects the prepared Fold 0 cache at `data/fold0` and uses `runs/resenc-m-fold0`. Pass `--run-name` to give each new experiment its own folder under `runs/`. The launcher refuses to mix experiments in one folder. See [`scripts/resenc_m.py`](scripts/resenc_m.py) for controlled experiments and [TA36 results](docs/ta36-results.md) for measured outcomes.

### Train and run TB56

TB56 extends TA36 with veins (labels 37–48, CTA only) and external carotid vessels (49–56, MRA only). Prepare the TB56 release, then fine-tune the UZH ResEnc M weights. Keep the `plans.json` that comes with the weights next to their `fold_4` folder:

```powershell
ta36 prepare --data <TB56 release folder> --cache data/fold0-tb56 --config configs/fold0-tb56.json
.venv/Scripts/python.exe -u scripts/resenc_m.py --track tb56 --trainer nnUNetTrainer_250epochs_SideSwap --pretrained-weights <UZH model folder>/fold_4/checkpoint_final.pth
```

The run is stored in `runs/resenc-m-tb56-lps-fold0`. Repeat the same command to resume it. Scans are read with `SimpleITKIO`, which keeps the native LPS orientation those weights were trained on. The launcher rejects pretrained weights that used a different reader. It keeps their output layers for classes with the same name (background and the 36 arteries), so only the 20 new classes start untrained. The `SideSwap` trainer mirrors half of the training patches left to right and swaps their `R-` and `L-` labels.

The UZH weights were trained on the TopAneu vessel labels, which probably include the Fold 0 validation patients. Do not report artery scores from this run as held-out results.

Predict one scan with the trained model:

```powershell
.venv/Scripts/python.exe scripts/infer_scan.py scan.nii.gz --track tb56 --modality ct --model-dir runs/resenc-m-tb56-lps-fold0/results/Dataset056_TB56Fold0/nnUNetTrainer_250epochs_SideSwap__nnUNetResEncUNetMPlans__3d_fullres
```

`--modality` (`ct` or `mr`) removes the classes that are never labeled in that scan type. The launcher applies the same rule before scoring. Without `--track tb56`, the script downloads and runs the released TA36 model.

## Repository map

| Path | Contents |
|---|---|
| `src/coordmednext_ta36/` | Preprocessing, CoordMedNeXt model, training, inference, and evaluation CLI |
| `configs/` | Fold 0 and class-balanced experiment settings |
| `scripts/` | nnU-Net ResEnc M launcher and controlled follow-up experiments |
| `docs/` | Results, experiment notes, and model release instructions |
| `viewer/` | Local browser-based scan and label viewer for TB56 or TA36 |
| `submission/topbrain-ta36/` | Grand Challenge adapter, smoke tests, and packaging scripts |
| `submission/topbrain-tb56/` | TB56 container: UZH artery ensemble plus our model for veins and external carotid vessels ([guide](submission/topbrain-tb56/README.md)) |
| `tests/` | Small tests for splitting, coordinates, inference geometry, and metrics |

Prepared data, run outputs, checkpoints, model packages, and container archives are excluded from Git. Follow the [submission guide](submission/topbrain-ta36/README.md) to rebuild the local package. Use the local viewer with Node.js via `cd viewer`, `npm.cmd install`, and `npm.cmd run dev` on Windows. It shows TB56 when `data/fold0-tb56` is prepared, otherwise TA36 from `data/fold0`. Predictions appear for the validation scans when they exist under `runs/`. The container's masks are read from `runs/tb56-container/predictions`.

## Scope and attribution

This work uses one patient-grouped fold and does not establish performance across all patients or on the hidden challenge set. The challenge leaders' results in the report use the official hidden set and must not be directly compared with this local Fold 0 score.

The [dataset release](https://zenodo.org/records/21972006) requires attribution and permission from the data owner for commercial use. See [`LICENSE`](LICENSE) for code terms and cite the [TopBrain report](https://doi.org/10.64898/2026.05.28.26354312) when using the data or model.
