# Stenosis detection results

The [stenosis container](../submission/topbrain-stenosis/README.md) grades each vessel from the shape of its label mask. All scores come from the [official metrics](https://github.com/CoWBenchmark/TopBrain_Eval_Metrics/tree/main/stenosis_det_metrics) as of 27 December 2026. The grading model never saw the scored patient: it was trained on the other 24 patients each time.

"Missing vessels only" is the simplest useful answer: it reports the vessels without a mask as missing and everything else as normal.

| Vessel masks | Scans | Accuracy ↑, missing vessels only | Accuracy ↑, model | Grade error ↓, missing vessels only | Grade error ↓, model |
|---|---:|---:|---:|---:|---:|
| Expert masks | 50 | 0.628 | **0.788** | 0.924 | **0.465** |
| Expert masks with simulated flaws | 50 | 0.628 | **0.773** | 0.924 | **0.510** |
| Submitted TB56 container | 10 | **0.847** | 0.833 | **0.444** | 0.468 |
| Our 56-class model alone, unseen scans | 10 | **0.845** | 0.812 | **0.454** | 0.515 |

Accuracy is the balanced accuracy (0 to 1). The grade error is the balanced mean absolute error (0 to 4).

## Grand Challenge validation phase

The container was submitted to [Validation-Stenosis-Det](https://topbrain2026.grand-challenge.org/evaluation/00e32119-c7e6-4366-b736-bd4ce2f5cd29/) on 28 December 2026. All six scans succeeded on an NVIDIA T4, within the limit of 15 minutes each.

| Metric | Score |
|---|---:|
| Balanced accuracy ↑ | 0.958 |
| Balanced mean absolute grade error ↓ | 0.105 |

This phase is a technical check, not a test on new patients. Its scans come from the public training set, which both the grading model and the UZH artery models were trained on. The table above is the better guide.

## Final test

The container and model that passed validation were submitted to [FinalTest-Stenosis-Det](https://topbrain2026.grand-challenge.org/evaluation/44107433-eb37-4097-8bd3-0e23cb955036/) on 29 December 2026. The run succeeded.

| Metric | Score |
|---|---:|
| Balanced accuracy ↑ | 0.693 |
| Balanced mean absolute grade error ↓ | 0.719 |

This is below both the validation phase and the local tests on predicted masks. Those tests covered only 10 scans from five patients. Grand Challenge gives no scores per vessel, so the cause is not known.

**The entry ranked 7th of 15** on the [final leaderboard](https://topbrain2026.grand-challenge.org/evaluation/finaltest-stenosis-det/leaderboard/), read on 1 January 2027 after the phase closed. It was 5th in accuracy and 8th in grade error. The 1st-ranked entry scored 0.726 and 0.668.

Training the other four folds would give predicted masks of unseen patients for all 50 scans instead of 10, so the grading model could learn from real segmentation errors. That was not done. It would take about 50 hours on the RTX 5060 Ti used here: Fold 0 took 12.6 hours, of which 10.5 were training.

## What this does and does not show

- **The simulated flaws are not an independent test.** They come from the same method, at another strength, as the flaws used in training.
- **The gain is clear on 50 scans.** With simulated flaws, it is +0.07 to +0.16 in accuracy (95% interval over patients).
- **On real predicted masks the model does worse than the simple answer.** On the 10 scans our 56-class model had not seen, the difference is −0.12 to −0.01 in accuracy. They come from only five patients with few affected vessels, but they are the most realistic test here.
- **Moderate and severe narrowing is mostly missed.** With simulated flaws, the model finds 34 of 43 occlusions, 5 of 13 moderate and none of 4 severe vessels. It also reports 107 of 930 normal vessels as narrowed or blocked.
- **The scores are slightly optimistic.** The measurements and grade weights were chosen on the same 50 scans.
- **The container's masks look better here than on new patients.** UZH trained its artery models on these scans.

A vessel was graded "missing" in the training data exactly when the expert mask had no voxels of it, in all 35 cases.

[`stenosis.json`](results/stenosis.json) has the scores per vessel. The published scores were computed inside the container image. To repeat them, locally or there:

```powershell
python scripts/stenosis_model.py evaluate --data <TB56 release folder> --metrics <TopBrain_Eval_Metrics>/stenosis_det_metrics/stenosis_metrics.py --predictions runs/tb56-container/predictions runs/resenc-m-tb56-lps-fold0/predictions --output docs/results/stenosis.json
```
