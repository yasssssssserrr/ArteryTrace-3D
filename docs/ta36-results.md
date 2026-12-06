# TA36 results

ArteryTrace-3D is a hobby project for exploring cerebral artery segmentation. The goal is to learn what works. With more data experiments, rare-artery sampling, or ensembling, we could investigate whether we can match or exceed the leading methods. That is a goal for future evaluation.

## Local Fold 0

All rows use the same five held-out patients, each with a CTA and MRA scan, and the same [official TA36 evaluator revision](https://github.com/CoWBenchmark/TopBrain_Eval_Metrics/tree/7d02e250d22330d3a9fe2408b86f1a3a271d3217). The model assigns 36 artery labels and background on the original scan grid.

| Model | Dice ↑ | clDice ↑ | Small-vessel F1 ↑ | Component error ↓ | Invalid neighbors ↓ |
|---|---:|---:|---:|---:|---:|
| [CoordMedNeXt](results/coordmednext.json) | 0.4441 | 0.4968 | 0.0881 | 2.7043 | 0.0316 |
| [Class-balanced CoordMedNeXt](results/coordmednext-balanced.json) | 0.5152 | 0.5672 | 0.4965 | 9.6419 | 0.3610 |
| [ResEnc M, best training patch score, epoch 129](results/resenc-m-epoch-129.json) | 0.6660 | 0.7129 | **0.6628** | 2.0527 | 0.1775 |
| [ResEnc M, latest save, epoch 549](results/resenc-m-epoch-549.json) | **0.6877** | **0.7547** | 0.5854 | **1.6466** | **0.0063** |

Epoch numbers follow the zero-based training log. Training stopped after 562 completed epochs. The released checkpoint came from the latest periodic save, after 550 completed epochs. Compared with epoch 129, it gains 2.2 percentage points in Dice and 4.2 in clDice, with a 7.7 point drop in small-vessel F1. Its Dice is **0.6757 for CTA** and **0.6997 for MRA**. The linked JSON reports have all 12 official metrics pooled and by modality.

## TopBrain 2026 TA36 hidden test

These are official hidden-test scores. Rank combines the challenge metrics, so a team can rank higher overall with lower clDice or small-vessel F1. Our local Fold 0 uses a different set of patients and does not establish a leaderboard rank.

| Rank | Entry | Dice ↑ | clDice ↑ | Small-vessel F1 ↑ | Reported method |
|---:|---|---:|---:|---:|---|
| 1 | [UZH organizer baseline](https://topbrain2026.grand-challenge.org/evaluation/33d1347b-fbcb-4324-94eb-cc5b5fda3f17/) | 0.814 | 0.866 | 0.844 | Ensemble of three architectures, foreground sampling, and losses that emphasize vessel classes and structure |
| 2 | [ArteryFlow](https://topbrain2026.grand-challenge.org/evaluation/291b39dd-15f2-4244-ab14-5924b8565b35/) | 0.769 | 0.828 | 0.680 | nnU-Net ResEnc M ensemble across five folds. Highest ranked external entry |
| 3 | [TopAneu Vessel Segmentation](https://topbrain2026.grand-challenge.org/evaluation/1c4170d2-749c-49a1-9aad-5cbc0987ad91/) | 0.763 | 0.834 | 0.742 | ResEnc M with additional augmentation and skeleton recall with Tversky loss |

Sources: [Official final-test leaderboard](https://topbrain2026.grand-challenge.org/evaluation/finaltest-ta36-seg/leaderboard/), [UZH organizer container](https://zenodo.org/records/21959166), [UZH inference code extracted from the container](https://github.com/Karol-G/topaneu2026/blob/submission/vessel_stage/nnunet_uzh/run_inference.py), and [third-place training recipe](https://github.com/irehmanar/TopBrain_ta36#2-model-2--36-class-vessel-segmentation-dataset302).
