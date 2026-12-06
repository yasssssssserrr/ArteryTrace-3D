# ArteryTrace-3D

A just-for-fun research project for TopBrain 2026 TA36. It segments one CTA or MRA scan into 36 artery classes and background. The repo includes a CoordMedNeXt baseline, an nnU-Net ResEnc M experiment, and a local 3D viewer.

The selected ResEnc M checkpoint achieved **0.688 Dice** and **0.755 clDice** on local Fold 0. We started with one patient fold and one model because it was a manageable experiment to run for fun. The leaderboard methods give us ideas to try next, including targeted rare-artery sampling and ensembles. Matching or exceeding their results would take further experiments and evaluation on the official hidden test set.

[Published model on Hugging Face](https://huggingface.co/Lopinx2/arterytrace-3d-resencm-ta36) · [Grand Challenge submission adapter](submission/topbrain-ta36/README.md) · [Local results and challenge leaderboard](docs/ta36-results.md) · [Model details and inference](docs/huggingface.md)

## Setup

Use Python 3.10, which the official evaluator requires. The following PowerShell commands create an environment and install the CUDA 12.8 build of PyTorch. For a CPU environment, use the `https://download.pytorch.org/whl/cpu` index and pass `--device cpu` to training and prediction.

```powershell
uv python install 3.10
uv venv --python 3.10 .venv
. .\.venv\Scripts\Activate.ps1
uv pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.8.0
uv pip install -e ".[test]"
git clone https://github.com/CoWBenchmark/TopBrain_Eval_Metrics.git data/vendor/TopBrain_Eval_Metrics
git -C data/vendor/TopBrain_Eval_Metrics checkout --detach 7d02e250d22330d3a9fe2408b86f1a3a271d3217
uv pip install -e data/vendor/TopBrain_Eval_Metrics
```

Install the evaluator in editable mode so it can read the TA36 neighbor-map JSON from the pinned source checkout. On Linux, activate with `source .venv/bin/activate`. On Windows, `.\.venv\Scripts\python.exe -m coordmednext_ta36` is equivalent to `ta36` if shell activation is disabled.

Download and extract the [official TopBrain release](https://zenodo.org/records/21972006). Pass the extracted directory that directly contains these folders to `--data`.

```text
TopBrain_Data_Release_Batches1n2nTA36_081726/
  imagesTr_topbrain/                     topcow_ct_001_0000.nii.gz, ...
  labelsTr_topbrain_v2_topaneu36class/    topcow_ct_001.nii.gz, ...
```

The pipeline uses TA36 IDs `0–36` from this release. The released archive contains 25 complete CTA/MRA pairs. Fold 0 holds out five patients (10 volumes) and trains on the other 20 patients (40 volumes). Data, caches, and runs are ignored by Git. The dataset is distributed under the terms in the release.

Fold 0 has no separate local test split. Keep both scans from each patient in the same partition.

## Run Fold 0

```powershell
ta36 prepare --data data/TopBrain_Data_Release_Batches1n2nTA36_081726 --cache data/fold0
ta36 train --cache data/fold0 --run runs/fold0 --device cuda
ta36 predict --cache data/fold0 --checkpoint runs/fold0/last.pt --output runs/fold0/predictions --device cuda
ta36 evaluate --cache data/fold0 --predictions runs/fold0/predictions --output runs/fold0/evaluation
```

- `prepare` checks modality pairs, image/label geometry, and label IDs. It writes the five patient lists, per-scan geometry and class counts, and any classes lost during resampling to `data/fold0/manifest.json`. The on-disk cache is built once. Use a new cache if you change the split seed or spacing.
- `train` uses only the training patients. `last.pt` records the model, optimizer, scheduler, and mixed-precision state at the last completed epoch. `run.json` records the configuration and environment. Add `--resume` to the same training command to continue from the last completed epoch with the same configuration. The final checkpoint follows the fixed training schedule.
- `predict` writes one `uint8` NIfTI per validation scan, with the original shape and affine. It publishes the prediction directory after all masks are written. Choose a new output directory for another prediction run.
- `evaluate` checks the exact Fold 0 case set and native geometry before calling `TopBrainEvaluation`. It writes the unmodified official `metrics.json` and a `summary.json` with the 12 scoring metrics pooled and by modality. These are local validation scores. Run the evaluator in a host environment because the upstream package automatically uses Grand Challenge paths inside Docker.

The split manifest can be retained after removing the generated per-case arrays. The evaluator, viewer, and ResEnc M launcher can still read it. To train or predict again with CoordMedNeXt, rerun `ta36 prepare` with `--cache data/fold0-rebuilt` and use that cache for the new run.

The default [configuration](configs/fold0.json) uses 0.6 mm spacing, 96³ patches and 25,000 training updates. To exercise the pipeline quickly, copy the configuration, reduce `epochs` and `steps_per_epoch`, and pass it to `train --config`. Keep the spacing and seed unchanged to reuse the prepared cache. A short run checks the pipeline and is unsuitable for comparing model quality.

## Model and experiment controls

- Preprocessing reorients to canonical RAS voxel axes, uses linear interpolation for intensity and nearest-neighbor interpolation for labels, and normalizes CTA and MRA separately.
- The four-resolution MedNeXt uses residual depthwise 3D blocks and a single 37-logit head. The image is conditioned on three whole-volume coordinate channels in `[-1, 1]`. Overlapping windows see the same coordinates for the same voxel. Coordinates encode position within each scan's coverage.
- Training uses Dice plus cross-entropy, with a mix of random and class-uniform foreground crop centers. The model has no left–right flips or topology-specific losses in this milestone. Set `coordinates` to `false` for the image-only comparison or `kernel_size` to `3` for the smaller-kernel comparison, with a separate run directory.
- MONAI blends overlapping logits with Gaussian weights before argmax. Predictions are mapped back to the source grid with nearest-neighbor interpolation. The classifier output is exported without component filtering or vessel relabeling.

## nnU-Net ResEnc M comparison

The comparison uses nnU-Net v2.8.1 and its full-resolution 3D residual encoder M preset. One training example is one CTA or one MRA. Each scan is reoriented to canonical axes and z-score normalized individually. Mirroring is disabled during augmentation and inference because TA36 distinguishes left and right arteries. The model learns from scratch with deep supervision. The upstream schedule uses 1,000 epochs of 250 updates, compared with 100 epochs of 250 updates for CoordMedNeXt. The scores compare complete training recipes with different compute budgets.

Run the following from the repository root after setting up the evaluator and preparing the Fold 0 manifest. Install nnU-Net in its own environment so its dependencies can evolve independently of the official evaluator.

```powershell
uv venv --python 3.10 .venv-nnunet
uv pip install --python .venv-nnunet/Scripts/python.exe --index-url https://download.pytorch.org/whl/cu128 torch==2.8.0
uv pip install --python .venv-nnunet/Scripts/python.exe nnunetv2==2.8.1 "torch==2.8.0+cu128"
.venv/Scripts/python.exe -u scripts/resenc_m.py
```

The documented run was stopped after 562 completed epochs. We evaluated two saved checkpoints on the ten held-out scans. The checkpoint saved at log epoch 549 is our release candidate, and both original training checkpoints remain available locally. Rerunning the launcher resumes the training schedule from the latest saved checkpoint.

- Completed CoordMedNeXt runs are copied once to `runs/baselines/fold0` and `runs/baselines/fold0-balanced`, including native predictions, the final checkpoint, the split manifest, run settings, raw official metrics, summary and SHA-256 checksums.
- The launcher fits the nnU-Net fingerprint and plan on the 40 training scans. It then applies the frozen plan to all 50 scans and supplies the existing Fold 0 patient assignments in `splits_final.json`. Training and native-grid validation use 40 and 10 scans respectively.
- Local model checkpoints and the two stopped-run evaluations live under `runs/resenc-m-fold0`. The [versioned results](docs/ta36-results.md) include all 12 aggregate metrics for both checkpoints.
- The generated nnU-Net dataset and preprocessing cache can be rebuilt by the launcher from the original scans and Fold 0 manifest. The archived CoordMedNeXt runs remain under `runs/baselines/`.

The [official ResEnc preset documentation](https://github.com/MIC-DKFZ/nnUNet/blob/master/documentation/resenc_presets.md) describes the model family. The [TopBrain 2025 challenge report](https://www.medrxiv.org/content/10.64898/2026.05.28.26354312v1.full) describes how earlier teams used nnU-Net on the earlier label set.

The [TA36 experiment plan](docs/ta36-experiments.md) records the competition targets and the baseline's main failure modes. Add `--centerline-recall` to the ResEnc M launcher to run the topology experiment on the same scan cache. It uses its own checkpoint and writes official scores to `runs/resenc-m-fold0/centerline-recall/evaluation`.

Use `--compare` to run the control and centerline experiment in sequence on one GPU. It waits for an active ResEnc M launch, reuses verified official results when present, and writes the difference for each metric to `runs/resenc-m-fold0/comparison.json`.

Use `--vessel-initialization` for the separate warm-start experiment. It fits vessel versus background for 100 epochs on the training patients using the same preprocessed volumes. It then transfers the compatible weights to the 37-class model, initializes new prediction layers, and runs the standard multiclass schedule. Its official scores are in `runs/resenc-m-fold0/vessel-initialization/evaluation`.

Use `--campaign` to queue the control and centerline comparison. It also scores the control checkpoint that had the highest running validation patch Dice, with reports under `runs/resenc-m-fold0/best-control`. It runs vessel initialization if none of these reaches both 0.763 Dice and 0.834 clDice on local Fold 0. This threshold sequences experiments. Report all official metrics and evaluate the selected recipe across patient folds before making a generalization claim.

## Explore scans in 3D

The local [NiiVue](https://github.com/niivue/niivue) viewer displays the original CTA/MRA scans, TA36 reference labels, and available Fold 0 model predictions. Install Node.js, prepare `data/fold0`, then run:

```powershell
cd viewer
npm.cmd install
npm.cmd run dev
```

Open the displayed local address. Filter by modality, select a scan and label source, and switch between the 3D artery map and scan slices. Drag to rotate in 3D or choose a slice plane and adjust label opacity over the original scan. The viewer reads the local dataset and does not upload scans. Colored labels help distinguish arteries but their color does not encode clinical information. This is a research visualization.

The [class-balanced experiment](configs/fold0-balanced.json) reuses the Fold 0 cache and changes only the loss. It averages Dice over artery classes present in the training patch. In cross-entropy, each present artery gets equal weight within foreground, and background and foreground each get half of the total weight when both are present. Train it in a separate run directory with `ta36 train --cache data/fold0 --config configs/fold0-balanced.json --run runs/fold0-balanced --device cuda`.

```powershell
python -m pytest -q
```

The tests cover paired splits, global coordinates across windows, repeatable training on a small fixture, native-grid restoration, and scoring an exact mask match through the official package.

[TopBrain TA36 challenge](https://topbrain2026.grand-challenge.org/) · [Official evaluator and label map](https://github.com/CoWBenchmark/TopBrain_Eval_Metrics/tree/7d02e250d22330d3a9fe2408b86f1a3a271d3217) · [MedNeXt paper](https://arxiv.org/abs/2303.09975)
