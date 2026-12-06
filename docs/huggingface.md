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

The release is a hobby and noncommercial research artifact. The [TopBrain data terms](https://zenodo.org/records/21972006) require attribution and permission from the data owner for commercial use of the dataset. Check the terms for your planned distribution or use of the trained weights before making the model public. The GitHub code license covers the code.

1. Create a private model at [New Model](https://huggingface.co/new), for example `YOUR-HF-NAME/arterytrace-3d-resencm-ta36`.
2. Authenticate with a write token from [Hugging Face Access Tokens](https://huggingface.co/settings/tokens). From the repository root, upload the prepared directory:

   ```powershell
   uv tool install huggingface_hub
   hf auth login
   hf upload YOUR-HF-NAME/arterytrace-3d-resencm-ta36 model-release/arterytrace-3d-resencm-ta36 .
   ```

3. Check **Files and versions** for the files above and **Model card** for the metrics and usage. [Hugging Face upload documentation](https://huggingface.co/docs/huggingface_hub/en/guides/upload#upload-from-the-cli)

The package contains no input scans, manual annotations, per-patient exports, split records, or training state. Its [model card](huggingface-model-card.md) has the inference command and input naming convention.
