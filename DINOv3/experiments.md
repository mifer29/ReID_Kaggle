# Kaggle submissions log

Competition: dlivp-2026-2027-urban-elements-re-id-challenge (metric: mAP@100, public LB).
Public LB uses ~49% of the test data (private 51% revealed on the final day): treat differences below ~0.005 as noise.

All 2026-12-05/06 inference experiments are independent single changes against the dino_80ep default config (not stacked).

| Date | Run | Model / training | Inference + post-processing | Public score | Notes |
|---|---|---|---|---|---|
| 2026-12-02 | dino_40ep | DINOv3 ViT-L/16, layer fusion, variant A (random hflip), URVAM + UrbAM (all splits), 40 epochs | default test config: TTA 224/256/320 + flip avg, class filter, CA-Jaccard, no hub suppression | 0.10941 | first DINOv3 baseline |
| 2026-12-05 | dino_80ep | same as above, 80 epochs | same as above | 0.11636 | +0.0070 vs 40 ep; only 47% of rank-1s unchanged vs 40 ep |
| 2026-12-05 | dino_80ep_hub0.01_top100 | 80 ep model | default + HUB_WEIGHT 0.01, HUB_TOPK 100 | 0.11365 | -0.0027 vs 80 ep (within noise, negative) |
| 2026-12-05 | dino_80ep_hub0.01_top10 | 80 ep model | default + HUB_WEIGHT 0.01, HUB_TOPK 10 | 0.11439 | -0.0020 vs 80 ep (within noise, negative) -> hub suppression dropped |
| 2026-12-06 | dino_80ep_merge | 80 ep model | default + CLASS_MERGE Container+RubbishBins | 0.11656 | +0.0002 (tie); kept for principled reason (train label noise) |
| 2026-12-06 | dino_80ep_norerank | 80 ep model | default but RERANK none | 0.09895 | CA-Jaccard is worth ~+0.017 |
| 2026-12-06 | dino_80ep_kr | 80 ep model | default but RERANK kreciprocal (k1 20, k2 6, lambda 0.3) | 0.11523 | -0.001 vs CA-Jaccard (tie) -> keep CA-Jaccard |
| 2026-12-06 | dino_80ep_camnorm | 80 ep model | default + CAM_NORM True | 0.11516 | -0.001 (tie) -> dropped |
| 2026-12-06 | dino_80ep_s320 | 80 ep model | default but SCALES [320] only (flip avg kept) | 0.11776 | +0.0014 vs multi-scale (tie); best public until 2026-12-07 |
| 2026-12-07 | dino_80ep_s320_facing | 80 ep model | s320 + signal facing penalty (FACING_BB 0.2, FACING_FF 0.4, FACING_STAGE before; weights from the UrbAM sweep on dinov3_A_dev epoch 40) | 0.12230 | +0.0045 vs s320 (edge of noise, agrees with UrbAM validation); best public so far |

## Local experiments

### Data facts (2026-12-07)
- Kaggle: query = c004 only (928 images); gallery (test) and train = c001-c003. Queries are taken driving in the
  opposite direction, and the Kaggle train set contains no opposite-direction images.
- Traffic signals are 63% of the queries (582/928).
- UrbAM-ReID has the same layout: query = c004 (517 images, 153 ids), test = c001/c002/c003 (597 images each),
  all query ids in test, identity labels (objectID). Class labels are in query_classes.csv / test_classes.csv
  (not in query.csv / test.csv); UrbAM calls signals 'trafficsign' (Kaggle: 'trafficsignal').
  -> Local validation: train with `DATASETS.URBAM_SPLITS "('train',)"`, evaluate on `UrbAM_ReID_test`.
  A model trained on all UrbAM splits (e.g. dinov3_A_80ep) must not be evaluated there.
- UrbAM train: c003 2379, c001 1651, c002 1612, c004 745 images; 169 of its 479 objects are seen from both
  directions (c004 + another camera) -> cross-direction training pairs exist outside the validation split.

### Signal facing probe (facing_probe.py)
- 200 hand-labelled train-split signals (label_facing.py): 122 front, 58 back, 20 unclear. No test images labelled.
- Logistic regression on frozen pretrained DINOv3 ViT-L features: 96.7% 5-fold accuracy (front/back);
  class probe for UrbAM: 96.8% (signal vs rest 98.3%).
- UrbAM true query-gallery signal pairs (confident predictions only): a back query's match shows a front in 89% of
  pairs (291 vs 37), a front query's match shows a back in only 61% (260 vs 164); corr(p_back q, g) = -0.36.
  Same-face pairs come from signs facing across the road (cross-street stop signs etc.), double-sided signs and
  stacked plates -> strong back-back penalty, weak or no front-front penalty.

### Facing penalty sweep (facing_sweep.py)
| Date | Checkpoint | Baseline UrbAM mAP | Best setting | Best UrbAM mAP | Notes |
|---|---|---|---|---|---|
| 2026-12-07 | dinov3_A_dev epoch 40 | 31.95% (signals 22.61%) | bb 0.2, ff 0.4, before | 32.78% (signals 23.88%) | +0.8; most bb 0.2-0.8 / any ff 'before' settings give +0.5-0.8 (noisy grid); 'after' always worse (re-ranked distances are on a smaller scale); bb 1.6 hurts |

### Gallery clustering sweep (cluster_sweep.py)
On top of the facing penalty (bb 0.2, ff 0.4, before). UrbAM gallery: 1791 images, 212 objects (~8.4 images each).

| Date | Checkpoint | Baseline UrbAM mAP | Best setting | Best UrbAM mAP | Notes |
|---|---|---|---|---|---|
| 2026-12-07 | dinov3_A_dev epoch 40 | 32.78% | thresh 0.8, alpha 0.75, min | 33.65% | +0.87; best at the largest threshold tried. Clusters are pure but small: precision 90.8% / recall 12.7% at 0.5, 77.5% / 35.0% at 0.8 -> same-object gallery images are far apart in feature space |
