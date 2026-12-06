# TopBrain TA36 submission adapter

This package adapts the released ArteryTrace-3D nnU-Net ResEnc M Fold 0 model to the official TopBrain 2026 Grand Challenge interface. It predicts 36 artery classes plus background for one CTA or MRA volume at a time.

This is a research submission candidate from one patient-grouped fold. It is not a clinical tool and does not claim to match the challenge winners. Local Fold 0 results are in [`../../docs/ta36-results.md`](../../docs/ta36-results.md).

## Model files

The checkpoint is downloaded separately from the public [Hugging Face model](https://huggingface.co/Lopinx2/arterytrace-3d-resencm-ta36). From this directory, run:

```powershell
hf download Lopinx2/arterytrace-3d-resencm-ta36 --local-dir model/arterytrace-3d-resencm-ta36
```

Keep the `arterytrace-3d-resencm-ta36` directory directly inside `model/`. The inference code uses the model mounted at `/opt/ml/model` by the Grand Challenge runtime. It converts the input `.mha` to a temporary NIfTI, runs the pinned nnU-Net model, and returns a label mask with the input geometry.

## Build and smoke test

Use Docker Desktop with the Linux engine and GPU support. Download the official TopBrain data and place one held-out CTA and one held-out MRA in the corresponding template test folders if replacing the bundled small interface fixtures. From this directory, run:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\test_run.ps1
```

The script builds the Linux/AMD64 CUDA 12.6 image, runs both modality interfaces with networking disabled and the challenge memory limit, and checks output geometry and label IDs. Device selection defaults to `auto`; use `-Device cpu` or `-Device cuda` to override it. This smoke check does not measure segmentation accuracy; use the official evaluator for that.

Verified locally: both bundled interface fixtures pass in the final CUDA 12.6 Docker image. The saved upload archive is 3,765,428,765 bytes (3.51 GiB compressed). Docker reports the unpacked image at about 10.99 GB, so the platform's image-size accounting should be confirmed when uploads are available. Full held-out CTA and MRA volumes pass through the same adapter on the host's CUDA 12.8 GPU. A full held-out MRA also passed in the earlier CUDA 12.6 container build. A full held-out CTA ran out of export-worker RAM in Docker Desktop's 15 GB allocation, so the complete full-size CUDA 12.6 container path still needs validation on a machine with the challenge's larger memory allocation (up to 31 GB).

## Package for Grand Challenge

After both local tests pass, build the image and model tarballs:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\save.ps1
```

The script retests both modalities, then writes `dist/arterytrace-ta36-resencm.tar.gz` and `dist/arterytrace-ta36-resencm-model.tar.gz`. Upload the first archive as the algorithm container and the second as its separate model resource. The image is configured for the challenge's CUDA 12.6 T4 runtime. Before using the single final-test submission, first confirm a successful run through the TA36 validation portal.

## Provenance

- Official template: [`CoWBenchmark/TopBrain_Algo_Submission`](https://github.com/CoWBenchmark/TopBrain_Algo_Submission), source revision `700b19faab7f53430f2ca1733a8b52b764e6eeec`.
- Model: nnU-Net v2.8.1 ResEnc M, one input channel, trained on the Fold 0 training patients; inference checkpoint saved after 550 completed epochs.
- Container dependencies: Python 3.11 slim, nnU-Net v2.8.1, SimpleITK 2.5.8, NumPy 2.2.6, and PyTorch 2.8.0+cu126.
