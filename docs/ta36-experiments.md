# TA36 competition targets

The project goal is to approach podium-level artery segmentation on CTA and MRA. ResEnc M is the backbone and the from-scratch run is the control for measuring improvements.

The 2026 assessment specifies twelve equally weighted metrics. The verified TA36 leaderboard and our stopped ResEnc M checkpoint scores are in [TA36 results](ta36-results.md). The campaign script uses the third-place entry's **0.763 Dice and 0.834 clDice** as thresholds to sequence its local experiments. [2026 scoring rules](https://topbrain2026.grand-challenge.org/assessment/)

The 2025 leading CTA entry (UZH) reported **79.1% Dice, 83.3% clDice and 67.8% side-road F1**. The leading MRA entry (KDH) reported **81.4%, 86.3% and 85.3%**, respectively. These give modality-specific targets for development. The earlier label sets and hidden test cohort differ from local Fold 0. [2025 challenge report, Table 3](https://www.medrxiv.org/content/10.64898/2026.05.28.26354312v1.full)

## What Fold 0 shows

Both archived CoordMedNeXt runs used the same five patients (five CTA and five MRA scans) and the same evaluator revision. The table shows pooled official metrics.

| Metric | Original | Class-balanced |
|---|---:|---:|
| Dice ↑ | 44.4% | 51.5% |
| clDice ↑ | 49.7% | 56.7% |
| Side-road F1 ↑ | 8.8% | 49.6% |
| Undersegmentation ratio ↓ | 46.2% | 14.0% |
| HD95 ↓ | 112.9 mm | 53.0 mm |
| Connected component error ↓ | 2.70 | 9.64 |
| Invalid neighbors ↓ | 0.032 | 0.361 |
| Background contamination ↓ | 2,155 voxels | 13,960 voxels |

CTA is the larger gap. The balanced run reached 46.3% CTA Dice and 32.7% CTA side-road F1, versus 56.8% and 61.0% on MRA. When artery identities are merged into one vessel class, CTA Dice fell from 72.0% to 67.8% with balancing. The number of correctly detected CTA side-road instances rose from 3 to 17, with 27 false positives in the balanced run. The lowest CTA class Dice included L-AICA (0.000), 3rd-A3 (0.038), and L-AChA (0.047). Third A2/A3 appeared in only two CTA training scans and three MRA training scans on the cached grid. These are development results from a small fold.

## Experiment sequence

1. **Establish the ResEnc M control.** Train on one CTA or MRA scan per example and use the same patient split and frozen training-only plan. Score all twelve official metrics at native resolution. Record per-artery results, CTA/MRA breakdowns and merged-foreground Dice.
2. **Test centerline recall.** The implemented variant adds a full-resolution, class-averaged centerline penalty to Dice and cross-entropy, with weight 0.1. It builds targets on the augmented label patch, keeps the standard loss at lower resolutions, and uses the same model at inference. The test is whether clDice and side-road F1 improve while connected-component error, invalid neighbors and background contamination stay controlled. Keep the split, image plan, augmentation and number of updates the same as the control. [Skeleton Recall paper](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/9904_ECCV_2024_paper.php)
3. **Test vessel initialization and CTA-specific preprocessing.** The implemented warm-start experiment fits vessel versus background for 100 epochs on the training patients, then transfers the compatible weights to the 37-class model. A published TA36 implementation uses a wide anatomical window and a narrower contrast window for CTA with percentile normalization for MRA. In our 20 CTA training scans, only 18.5% of sampled labeled vessel voxels fell between 300 and 600 HU on average. Keep a wide anatomical channel if we test that narrow window. The organizer weights used the released TA36 labels, so treat them as an external challenge reference until the training cohorts are verified for local evaluation. [Published TA36 preprocessing](https://huggingface.co/ignacio-ms/topbrain#preprocessing-required-and-not-recoverable-from-the-weights) · [Organizer baseline provenance](https://topbrain2026.grand-challenge.org/topbrain2026/)
4. **Escalate with evidence.** If the merged vessel mask remains weak, test a vessel-probability prior supplied by a binary model. Generate training priors out of fold and held-out priors using models that never saw those patients. If masks are good but false fragments dominate, compare conservative component filtering with the untouched outputs and measure side-road recall loss. Check the selected recipe across all patient-grouped folds, then freeze it before scoring on an independent test set.

The fragment ablation applies one rule to the archived balanced predictions. It caps the cutoff at 1 mm³, uses the fifth percentile of labeled training artery volumes for each modality, and applies the cutoff only to classes seen on at least five training scans of that modality. It keeps the largest component for every predicted artery. Its official Fold 0 evaluation is stored separately so the original archive remains a reliable comparison.

On Fold 0, the rule reduced pooled connected-component error from **9.64 to 4.89** and invalid neighbors from **0.361 to 0.189**. Pooled Dice moved from 51.52% to 51.69% and clDice from 56.72% to 57.93%. CTA side-road F1 stayed at 32.72%. MRA side-road F1 fell from 61.03% to 60.29%. Keep this as an ablation and verify branch retention on independent patients before using the filter in a final recipe.

```powershell
.venv/Scripts/python -m scripts.ta36_fragment_ablation --predictions runs/baselines/fold0-balanced/predictions --output runs/fold0-balanced-fragment-ablation
```
