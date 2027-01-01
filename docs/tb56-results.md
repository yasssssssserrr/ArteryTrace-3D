# TB56 results

TB56 has 36 arteries (labels 1–36), veins (37–48, CTA only) and external carotid vessels (49–56, MRA only). The [submission container](../submission/topbrain-tb56/README.md) takes the arteries from the unmodified [UZH TA36 ensemble](https://zenodo.org/records/21959166) and the new vessels from this project's model, which was fine-tuned from UZH's ResEnc M weights.

**Only the [final test](#final-test) measures performance on hidden scans.** UZH trained its models on the same TopBrain release, so the artery scores are inflated in the local and validation tables. Only the veins and external carotids of the five held-out patients were new to our model's training labels. The cleanup rule was also chosen on those patients.

## Local Fold 0

Ten scans from five patients held out of our training, scored with the [official TB56 evaluator](https://github.com/CoWBenchmark/TopBrain_Eval_Metrics/tree/4015ea5ec5103fc152f47fd29fd813d1fc0ea11e).

| Model | Dice ↑ | CTA Dice ↑ | MRA Dice ↑ | clDice ↑ | Side-road F1 ↑ | Component error ↓ | HD95 (mm) ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| [Submitted container](results/tb56-container.json) | 0.887 | 0.872 | 0.903 | 0.948 | 0.967 | 0.236 | 6.62 |
| [Our 56-class model alone](results/tb56-resenc-m.json) | 0.767 | 0.742 | 0.792 | 0.849 | 0.873 | 1.105 | 18.04 |

The linked JSON reports have all 12 official metrics pooled and by modality.

## Grand Challenge validation phase

The container was submitted to [Validation-TB56-Seg](https://topbrain2026.grand-challenge.org/evaluation/74bce336-11eb-43b9-8f8c-8323c2280af9/) on 27 December 2026. All six scans succeeded on an NVIDIA T4 in 5 to 8 minutes each, against a limit of 15 minutes.

| Metric | Mean ± SD |
|---|---:|
| Dice ↑ | 0.911 ± 0.040 |
| clDice ↑ | 0.963 ± 0.034 |
| Component error ↓ | 0.147 ± 0.095 |
| HD95 (mm) ↓ | 3.458 ± 5.819 |
| Invalid neighbors ↓ | 0.000 ± 0.000 |
| Side-road vessel F1 ↑ | 0.917 ± 0.223 |
| Foreground contamination ratio ↓ | 0.001 ± 0.003 |
| Foreground contamination sources ↓ | 0.021 ± 0.030 |
| Undersegmentation ratio ↓ | 0.035 ± 0.023 |
| Undersegmented classes ↓ | 0.196 ± 0.113 |
| Background contamination voxels ↓ | 1236 ± 2607 |
| Background contamination sources ↓ | 4.500 ± 1.975 |

This phase is a technical check. Its six scans come from the public training set (patients 004, 017 and 022), and our model trained on 017 and 022. The organizers ask teams not to select models with it, so its scores and ranking say little about the hidden test.

## Final test

The same container and model were submitted to FinalTest-TB56-Seg on 28 December 2026. The organizers published the [result](https://topbrain2026.grand-challenge.org/evaluation/45281eb0-dcc0-439b-b22c-7cce45bb3444/) on 29 December 2026.

| Metric | Mean ± SD |
|---|---:|
| Dice ↑ | 0.811 ± 0.040 |
| clDice ↑ | 0.864 ± 0.040 |
| Component error ↓ | 0.593 ± 0.133 |
| HD95 (mm) ↓ | 15.902 ± 10.402 |
| Invalid neighbors ↓ | 0.011 ± 0.028 |
| Side-road vessel F1 ↑ | 0.853 ± 0.165 |
| Foreground contamination ratio ↓ | 0.020 ± 0.013 |
| Foreground contamination sources ↓ | 0.301 ± 0.103 |
| Undersegmentation ratio ↓ | 0.103 ± 0.041 |
| Undersegmented classes ↓ | 0.381 ± 0.120 |
| Background contamination voxels ↓ | 1554 ± 1668 |
| Background contamination sources ↓ | 8.250 ± 2.725 |

**The entry ranked 13th of 23** on the [final leaderboard](https://topbrain2026.grand-challenge.org/evaluation/finaltest-tb56-seg/leaderboard/), read on 1 January 2027 after the phase closed. The ranking is the mean position over the metrics, 12.6 for this entry.

| Metric | This entry | Position | 1st-ranked entry |
|---|---:|---:|---:|
| Dice ↑ | 0.811 | 8 | 0.824 |
| clDice ↑ | 0.864 | 9 | 0.875 |
| Side-road vessel F1 ↑ | 0.853 | 11 | 0.876 |
| HD95 (mm) ↓ | 15.902 | 12 | 14.992 |
| Component error ↓ | 0.593 | 19 | 0.211 |
| Invalid neighbors ↓ | 0.011 | 19 | 0.000 |

The overlap scores are close to the best ones. The weakest positions are for separate stray pieces and for vessels that touch the wrong neighbor.
