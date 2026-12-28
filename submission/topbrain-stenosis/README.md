# TopBrain stenosis detection submission

One Grand Challenge container that grades 24 vessels in a CTA scan, or 17 in an MRA scan, as normal, moderate, severe, occluded or missing:

1. The [TB56 container](../topbrain-tb56/README.md) labels the vessels. Its artery labels are the organizers' published UZH models, which any description of a submission has to disclose.
2. A vessel without voxels is missing. So is an ophthalmic artery under 2.9 mm³.
3. Every other vessel is measured: size, narrowest point against the width beside it, loose pieces, and gaps to the vessels it should join.
4. A small tree model compares these measurements with healthy vessels and with the other side, and picks the grade.

See [the results](../../docs/stenosis-results.md) for scores and limits.

## Train, build and export

Build the TB56 image first. Then run from the repository root with Docker Desktop started. Training takes about three minutes on the CPU. It runs inside the image, so that the model and the container use the same scikit-learn version.

```powershell
docker run --rm --network=none --shm-size=4g --user root --entrypoint python -e PYTHONPATH=/repo/src -v "${PWD}/src:/repo/src:ro" -v "${PWD}/scripts:/repo/scripts:ro" -v "<TB56 release folder>:/data:ro" -v "${PWD}/submission/topbrain-stenosis:/out" arterytrace-tb56 /repo/scripts/stenosis_model.py train --data /data --output /out/stenosis.joblib
docker build --tag arterytrace-stenosis --file submission/topbrain-stenosis/Dockerfile .
```

Test it on a folder with the challenge's `inputs.json` and `images/`. Add `-e TB56_DEVICE=cpu` on an RTX 50 card, which the CUDA 12.6 image does not support:

```powershell
docker run --rm --network=none --memory=31g --shm-size=8g --gpus=all -v "<input folder>:/input:ro" -v "<empty output folder>:/output" -v "${PWD}/submission/topbrain-tb56/model:/opt/ml/model:ro" arterytrace-stenosis
```

Export it from Git Bash:

```bash
mkdir -p submission/topbrain-stenosis/dist
docker save arterytrace-stenosis:latest | gzip > submission/topbrain-stenosis/dist/arterytrace-stenosis.tar.gz
```

The model upload holds the same `arterytrace-tb56` folder as the TB56 one. Grand Challenge rejects a file that another algorithm already uses, so add a text file to the archive to make it a different one. Set the algorithm to a T4 GPU and 32 GB of memory.
