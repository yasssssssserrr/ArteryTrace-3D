<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/logo-dark.svg">
    <img src="docs/images/logo-light.svg" alt="ArteryTrace-3D" height="72">
  </picture>
</h1>

**ArteryTrace-3D turns a 3D CT or MR angiogram into a color-coded map of the brain's vessels.** It labels the 56 vessel classes of the TopBrain 2026 TB56 track: 36 arteries, 12 vein classes (CTA only) and 8 external carotid classes (MRA only). A browser viewer shows the map in 3D or on top of the original scan. This is an independent research project and is not for clinical use.

![The viewer with a 3D map of the arteries and veins in a CT angiogram, labeled by the submitted container](docs/images/viewer.webp)

*The viewer with the submitted container's vessel map for one public CT angiogram (`topcow_ct_004`). Each color is a vessel class. UZH's artery models were trained on the same public dataset. The image comes from the [TopBrain data release](https://doi.org/10.5281/zenodo.21972006) by the TopBrain Challenge Organizers and follows the dataset's non-commercial terms, not this repository's MIT license.*

**[Open the viewer demo](https://yasssssssserrr.github.io/ArteryTrace-3D/)** · **[Download the 56-class model](https://huggingface.co/Lopinx2/arterytrace-3d-resencm-tb56)**

## How it works

```mermaid
flowchart LR
    A[CTA or MRA scan] --> B[LPS orientation, resampling and normalization]
    B --> C[UZH TA36 ensemble: 3 published models]
    B --> D[Our ResEnc M: 56 vessel classes]
    C --> E[36 arteries]
    D --> F[Veins and external carotids where no artery was found]
    E --> G[Remove small pieces]
    F --> G
    G --> H[Mask on the input scan grid]
```

The arteries come from the organizers' [published UZH models](https://zenodo.org/records/21959166) (Huang, Yang et al., CC BY 4.0), used unchanged. The veins and external carotids come from this project's nnU-Net ResEnc M, fine-tuned from UZH's ResEnc M weights.

## Results

| TB56 segmentation | Dice | clDice | Side-road F1 |
|---|---:|---:|---:|
| **Submitted container, final test on hidden scans** | **0.811** | **0.864** | **0.853** |
| Submitted container, local Fold 0 (10 scans) | 0.887 | 0.948 | 0.967 |
| Our 56-class model alone, local Fold 0 (10 scans) | 0.767 | 0.849 | 0.873 |

**Only the final test measures performance on hidden scans.** The container ranked 13th of 23 there. The local scores are inflated, because UZH trained its models on the same public scans. See [TB56 results](docs/tb56-results.md) for all metrics and limits.

## Stenosis detection

A second container, for the TopBrain stenosis track, measures the labeled vessels and grades 24 of them as normal, narrowed, blocked or missing. With expert masks of patients the grading model had not seen, it scores clearly better than only reporting missing vessels. On the 10 scans tested with predicted masks, which is what the container works with, it does not. The container passed Grand Challenge's validation phase on 28 December 2026 and scored 0.693 balanced accuracy and 0.719 grade error in the final test, where it ranked 7th of 15. See [stenosis results](docs/stenosis-results.md) and the [container guide](submission/topbrain-stenosis/README.md).

## Set up

Use Python 3.10. Install `uv`, then create the main environment with the pinned [official evaluator](https://github.com/CoWBenchmark/TopBrain_Eval_Metrics/tree/4015ea5ec5103fc152f47fd29fd813d1fc0ea11e):

```powershell
uv python install 3.10
uv venv --python 3.10 .venv
uv pip install --python .venv/Scripts/python.exe --index-url https://download.pytorch.org/whl/cu128 torch==2.8.0
uv pip install --python .venv/Scripts/python.exe -e ".[stenosis,test]"
git clone https://github.com/CoWBenchmark/TopBrain_Eval_Metrics.git data/vendor/TopBrain_Eval_Metrics
git -C data/vendor/TopBrain_Eval_Metrics checkout --detach 4015ea5ec5103fc152f47fd29fd813d1fc0ea11e
uv pip install --python .venv/Scripts/python.exe -e data/vendor/TopBrain_Eval_Metrics
. .\.venv\Scripts\Activate.ps1
```

nnU-Net uses a second environment, so its dependencies do not change the evaluator's:

```powershell
uv venv --python 3.10 .venv-nnunet
uv pip install --python .venv-nnunet/Scripts/python.exe --index-url https://download.pytorch.org/whl/cu128 "torch==2.8.0"
uv pip install --python .venv-nnunet/Scripts/python.exe nnunetv2==2.8.1 "torch==2.8.0+cu128" pytest==8.4.2
```

Run the tests in both environments. The container tests need nnU-Net, so the main environment skips one of them:

```powershell
python -m pytest
.venv-nnunet/Scripts/python.exe -m pytest tests/test_tb56_submission.py
```

Download the TB56 data release linked from the [challenge website](https://topbrain2026.grand-challenge.org/) and extract it under `data/`. The folder passed to `--data` must contain `imagesTr_topbrain/` and `labelsTr_TB56/`. Put the UZH models in `data/pretrained/uzh_ta36`.

## Prepare, train and predict

Run from the repository root in the `.venv` environment:

```powershell
arterytrace prepare --data <TB56 release folder>
python -u scripts/resenc_m.py --trainer nnUNetTrainer_250epochs_SideSwap --pretrained-weights <UZH ResEnc M folder>/fold_4/checkpoint_final.pth
```

`prepare` checks every scan and label and writes the patient split to `data/fold0-tb56`: 20 patients for training and five for validation, with both scans of a patient always on the same side.

The launcher trains, predicts the validation scans and scores them with the official evaluator. The run is stored in `runs/resenc-m-tb56-lps-fold0`. Repeat the same command to resume it, or pass `--run-name` to start another experiment in its own folder. On an RTX 5060 Ti with 16 GB, the whole run took 12.6 hours, of which 10.5 were training.

- Scans are read with `SimpleITKIO`, which keeps the native LPS orientation the UZH weights were trained on. Weights trained with a different reader are rejected.
- The output layers for the 36 arteries and background are kept from the UZH weights, so only the 20 new classes start untrained.
- The `SideSwap` trainer mirrors half of the training patches left to right and swaps their `R-` and `L-` labels.

Predict one scan with the trained model:

```powershell
python scripts/infer_scan.py scan.nii.gz --modality ct --model-dir runs/resenc-m-tb56-lps-fold0/results/Dataset056_TB56Fold0/nnUNetTrainer_250epochs_SideSwap__nnUNetResEncUNetMPlans__3d_fullres
```

The [published model folder](https://huggingface.co/Lopinx2/arterytrace-3d-resencm-tb56) works as `--model-dir` too. On Windows, three scans used 13 to 21 GB of memory at their peak, counting RAM and page file together. The largest MRA scan of the dataset used 16 GB.

`--modality` (`ct` or `mr`) removes the classes that are never labeled in that scan type. To score a folder of validation masks, use `arterytrace evaluate --predictions <folder> --output <folder>`.

## Build the container and use the viewer

The [container guide](submission/topbrain-tb56/README.md) explains how to build, test and export the Grand Challenge container.

The viewer needs Node.js and the prepared split. It shows the validation predictions found in `runs/resenc-m-tb56-lps-fold0` and `runs/tb56-container/predictions`:

```powershell
cd viewer
npm.cmd install
npm.cmd run dev
```

The [online demo](https://yasssssssserrr.github.io/ArteryTrace-3D/) is the same viewer with four scans of two held-out patients, reduced to 8-bit gray values. To rebuild it from the repository root:

```powershell
npm.cmd --prefix viewer run build
.venv\Scripts\python.exe scripts\export_viewer_demo.py viewer\dist
```

The built folder is published from the `gh-pages` branch. Its scans and reference labels follow the dataset's terms, not this repository's MIT license.

## Repository map

| Path | Contents |
|---|---|
| `src/arterytrace/` | Data checks, patient split, official scoring and stenosis grading |
| `scripts/` | nnU-Net ResEnc M training, single-scan prediction, stenosis model and viewer demo export |
| `submission/topbrain-tb56/` | Grand Challenge container for vessel segmentation |
| `submission/topbrain-stenosis/` | Grand Challenge container for stenosis detection |
| `viewer/` | Browser viewer for scans and vessel labels |
| `docs/` | Results |
| `tests/` | Tests for the split, training launcher, prediction, containers and scoring |

Data, run outputs, checkpoints, model packages and container archives are excluded from Git.

## Attribution

The [dataset release](https://zenodo.org/records/21972006) requires attribution, and commercial use needs permission from the data owner. See [`LICENSE`](LICENSE) for code terms and cite the [TopBrain report](https://doi.org/10.64898/2026.05.28.26354312) when using the data or model.
