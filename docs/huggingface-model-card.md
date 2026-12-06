---
tags:
  - medical-imaging
  - image-segmentation
  - nnunet
  - angiography
  - topbrain-ta36
---

# ArteryTrace-3D ResEnc M TA36

This is a just-for-fun research model for labeling 36 cerebral artery classes in a CTA or MRA scan. It uses nnU-Net v2.8.1 ResEnc M, one input channel, and one model from Fold 0. It is intended for noncommercial research and experimentation. Clinical use requires independent validation.

## Training and evaluation

Training used 40 scans from 20 patients in the [TopBrain Challenge Data Release](https://doi.org/10.5281/zenodo.21972006), published by the TopBrain Challenge Organizers. The released weights were saved after 550 completed epochs, at zero-based log epoch 549. The model was trained from scratch, with mirroring disabled, using the training fold's plan and standard nnU-Net Dice and cross-entropy loss.

| Local Fold 0 | Scans | Dice | clDice | Small-vessel F1 |
|---|---:|---:|---:|---:|
| All | 10 | 0.6877 | 0.7547 | 0.5854 |
| CTA | 5 | 0.6757 | 0.7550 | 0.4056 |
| MRA | 5 | 0.6997 | 0.7544 | 0.6396 |

The 10 validation scans come from five patients held out as CTA/MRA pairs. Results are from the official TA36 evaluator on the native image grid. They are local validation results. See [evaluation-summary.json](evaluation-summary.json) for all 12 aggregate metrics and [the ArteryTrace-3D source repository](https://github.com/yasssssssserrr/ArteryTrace-3D) for experiment details and hidden-test leaderboard references.

## Run inference

Install `nnunetv2==2.8.1` with a PyTorch build suitable for your device. Download the model repository as a folder and add your NIfTI scans to an input folder with names such as `case01_0000.nii.gz`. Run the command from an environment with nnU-Net on PATH:

```text
nnUNetv2_predict_from_modelfolder -i input -o predictions -m arterytrace-3d-resencm-ta36 -f 0 -chk checkpoint_latest.pth --disable_tta -npp 1 -nps 1 -device cuda
```

Use `-device cpu` for CPU inference. Use the original CTA or MRA intensities and preserve the NIfTI affine. The bundled plans apply preprocessing, and the output segmentation uses the input image grid. The `labels` field in `dataset.json` maps names to IDs, with 0 for background. The inference checkpoint omits the optimizer and cannot resume training.

## Data attribution

The [TopBrain Challenge Data Release](https://zenodo.org/records/21972006) requires attribution and permission from the data owner for commercial use of the dataset. Cite the [TopBrain report](https://doi.org/10.64898/2026.05.28.26354312) and the [TopCoW benchmark](https://doi.org/10.1056/AIdbp2500994).
