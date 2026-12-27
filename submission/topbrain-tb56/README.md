# TopBrain TB56 submission

One Grand Challenge container that labels 56 vessels in a CTA or MRA scan:

- **Arteries (1–36)** come from the unmodified [UZH TA36 ensemble](https://zenodo.org/records/21959166) (Huang, Yang et al., CC BY 4.0): ResEnc M, plain U-Net and PrimusV3S, fused by averaging their probabilities.
- **Veins (37–48, CTA) and external carotid vessels (49–56, MRA)** come from this project's TB56 model. They only fill voxels where the ensemble found no artery.

Any description of a submission has to disclose that the artery labels are the organizers' published models.

Scans are predicted in LPS and returned in their original orientation. Components of up to 10 voxels are removed, as in the UZH container. Veins and external carotids also lose pieces smaller than a tenth of their largest piece, which scored better than the 10-voxel rule alone on the five validation patients.

## Prepare, test and export

Run from the repository root, with Docker Desktop started and the UZH models in `data/pretrained/uzh_ta36`:

```powershell
.venv-nnunet\Scripts\python.exe submission\topbrain-tb56\prepare_model.py <TB56 nnU-Net model folder>
powershell.exe -NoProfile -ExecutionPolicy Bypass -File submission\topbrain-tb56\test_run.ps1
powershell.exe -NoProfile -ExecutionPolicy Bypass -File submission\topbrain-tb56\test_run.ps1 -Save
```

The model folder is the one that contains `fold_0/checkpoint_final.pth`. Pass `-InputRoot` to test other scans in the same `interf0` (MRA) and `interf1` (CTA) layout. `-Save` writes the container and the model archive to `dist/`. Upload them separately, and set the algorithm to a T4 GPU and 32 GB of memory.
