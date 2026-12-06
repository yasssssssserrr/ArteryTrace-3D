# Hugging Face model release

The upload folder is `model-release/arterytrace-3d-resencm-ta36`. Run the following from the repository root with the documented checkpoint present to create it.

```powershell
.venv-nnunet/Scripts/python.exe scripts/export_hf_model.py
```

Upload the folder contents to a **Model** repository. Keep the directory layout, including `fold_0`.

| File | Purpose |
|---|---|
| `README.md` | Model card, data attribution, evaluation and inference instructions |
| `plans.json`, `dataset.json` | nnU-Net architecture, preprocessing and label mapping |
| `fold_0/checkpoint_latest.pth` | Inference weights from the evaluated epoch 549 save |
| `evaluation-summary.json`, `release.json` | Aggregate scores and SHA-256 provenance |

The release is a hobby and noncommercial research artifact. The [TopBrain data terms](https://zenodo.org/records/21972006) require attribution and permission from the data owner for commercial use of the dataset. The GitHub code license covers the code; it does not replace the data terms.

The model has been published publicly as [Lopinx2/arterytrace-3d-resencm-ta36](https://huggingface.co/Lopinx2/arterytrace-3d-resencm-ta36). The upload is recorded in [Hugging Face commit `c6be69c`](https://huggingface.co/Lopinx2/arterytrace-3d-resencm-ta36/commit/c6be69cbb8afc03d7c82afb87caebe545bb6ff3b). The repository contains the inference checkpoint, model configuration, model card, and aggregate evaluation summary; it does not contain training scans or per-patient exports.

To recreate the upload, authenticate with a write token from [Hugging Face Access Tokens](https://huggingface.co/settings/tokens), then run from the repository root:

   ```powershell
   uv tool install huggingface_hub
   hf auth login
   hf upload Lopinx2/arterytrace-3d-resencm-ta36 model-release/arterytrace-3d-resencm-ta36 .
   ```

Check **Files and versions** for the files above and **Model card** for the metrics and usage. [Hugging Face upload documentation](https://huggingface.co/docs/huggingface_hub/en/guides/upload#upload-from-the-cli)

The package contains no input scans, manual annotations, per-patient exports, split records, or training state. Its [model card](huggingface-model-card.md) has the inference command and input naming convention.
