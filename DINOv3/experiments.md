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
| 2026-12-07 | dino_80ep_s320_facing | 80 ep model | s320 + signal facing penalty (FACING_BB 0.2, FACING_FF 0.4, FACING_STAGE before; weights from the UrbAM sweep on dinov3_A_dev epoch 40) | 0.12230 | +0.0045 vs s320 (edge of noise, agrees with UrbAM validation); best public until 2026-12-08 |
| 2026-12-07 | dino_80ep_s320_facing_gc | 80 ep model | s320 + facing (0.2 / 0.4 / before) + GCLUSTER thresh 0.8, alpha 0.75, min | 0.12230 | identical to the run without clustering -> almost certainly the same CSV was uploaded (clustering does work in update.py, see next row); not a valid result |
| 2026-12-08 | dino_80ep_s320_facing2_gc | 80 ep model | s320 + facing (bb 0.8, ff 0.05, before) + GCLUSTER thresh 1.0, alpha 0.75, min (both tuned on dinov3_A_dev epoch 75) | 0.12823 | +0.0059 vs 0.12230 (above noise); UrbAM predicted +1.75 for both together; best public until 2026-12-10 |
| 2026-12-09 | dino_xdir_e75 | dinov3_A_dev_xdir epoch 75: cross-direction sampler + triplet, URVAM + UrbAM **train split only** (no UrbAM query/test), 120-epoch schedule | s320, no facing, no clustering | 0.11664 | ties dino_80ep s320 (0.11776) with less training data |
| 2026-12-09 | dino_xdir_e75_fgc | same | s320 + facing (bb 0.8, ff 0.1, before) + GCLUSTER 1.0 / 0.75 / min (tuned on this checkpoint) | 0.12694 | +0.0103 from post-processing (same as on dino_80ep: +0.0105); ties the best 0.12823 |
| 2026-12-10 | dino_80ep_xdir | DINOv3 ViT-L/16, variant A, URVAM + UrbAM (all splits), 80 epochs, cross-direction sampler + triplet | default test config (TTA 224/256/320 + flip, class filter, CA-Jaccard), no facing, no clustering | 0.12253 | +0.0062 vs dino_80ep with the same inference (0.11636): cross-direction training helps on Kaggle |
| 2026-12-10 | dino_80ep_xdir_fgc | same | s320 + facing (bb 0.8, ff 0.1, before) + GCLUSTER 1.0 / 0.75 / min (from the xdir dev sweeps) | 0.12624 | +0.0037 vs the plain run (on dino_80ep post-processing gave +0.0105); -0.002 vs best 0.12823 (tie) |
| 2026-12-10 | ens_80ep_xdir_fgc | ensemble.py: mean of the final distance matrices of dino_80ep_s320_facing2_gc + dino_80ep_xdir_fgc | each run with its own post-processing (s320 + facing + GCLUSTER 1.0 / 0.75 / min) | **0.13274** | +0.0045 vs best single (0.12823); best public so far |
| 2026-12-11 | dino_cs_xdir_dev_fgc | dinov3_A_dev_cs_xdir epoch 80: per-class shapes (crosswalk 128x512, rubbishbins 320x192) + single-class batches + xdir, UrbAM train split only | s320 + facing (0.4 / 0.2 / before) + GCLUSTER 0.8 / 0.75 / min, with INPUT.CLASS_SIZES | 0.11431 | -0.0126 vs the xdir dev model (0.12694); matches the -1.3 on UrbAM |
| 2026-12-11 | ens3_cw | ensemble.py per-class: crosswalk 1,1,2 (dino80 fgc, 80ep_xdir fgc, cs dev), all other classes 1,1,0 | as the members | 0.13185 | -0.0009 vs 0.13274 (tie): the crosswalk gain seen on UrbAM does not show on Kaggle |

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

- Kaggle crop sizes (median W x H, W/H): Crosswalk 424x67, 6.9 (p10-p90 4.0-12.2); Container 62x79, 0.83;
  RubbishBins 36x58, 0.62; trafficsignal 30x35, 0.90 (short side ~27 px). The square 256 resize squashes
  crosswalks ~4x and blows signals up ~8x (no detail to gain from larger inputs) -> INPUT.CLASS_SIZES
  (crosswalk 128x512, rubbishbins 320x192) with DATALOADER.CLASS_BATCHES (2026-12-09).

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
| 2026-12-08 | dinov3_A_dev best (epoch 75) | 32.27% (signals 23.67%) | bb 0.8, ff 0.05, before | 32.86% (signals 24.78%) | +0.6; bb 0.2-0.8 with ff <= 0.2 all give +0.4-0.6; ff 0.4 now hurts (epoch-40 best was noise); old setting bb 0.2 / ff 0.4 = 32.43% |

### Gallery clustering sweep (cluster_sweep.py)
On top of the facing penalty (bb 0.2, ff 0.4, before). UrbAM gallery: 1791 images, 212 objects (~8.4 images each).

| Date | Checkpoint | Baseline UrbAM mAP | Best setting | Best UrbAM mAP | Notes |
|---|---|---|---|---|---|
| 2026-12-07 | dinov3_A_dev epoch 40 | 32.78% | thresh 0.8, alpha 0.75, min | 33.65% | +0.87; best at the largest threshold tried. Clusters are pure but small: precision 90.8% / recall 12.7% at 0.5, 77.5% / 35.0% at 0.8 -> same-object gallery images are far apart in feature space |
| 2026-12-08 | dinov3_A_dev best (epoch 75) | 32.86% | thresh 1.0, alpha 0.75, min | 34.02% | +1.16; thresh 0.8 / alpha 0.75 / min again +0.87 (stable across checkpoints). Precision / recall: 92.2% / 12.7% at 0.5, 74.6% / 35.3% at 0.8, 66.9% / 50.5% at 1.0 |

### Cross-direction training (dinov3_A_dev_xdir: CROSS_DIR_SAMPLER + CROSS_DIR_TRIPLET, URBAM_SPLITS train)
UrbAM validation: 517 queries = 318 trafficsign, 91 container, 88 crosswalk, 20 rubbishbins.

| Date | Checkpoint | Full pipeline, no penalty | Signals | Non-signals (derived) | Best facing | Clustering (on bb 0.8 / ff 0.05) |
|---|---|---|---|---|---|---|
| 2026-12-07 | dinov3_A_dev epoch 40 (reference) | 31.95% | 22.61% | ~46.9% | bb 0.2 / ff 0.4: +0.8 | thresh 0.8 / 0.75 / min: +0.87 |
| 2026-12-08 | xdir best at that time = epoch 30 (xdir_best_now.pth; compared to dev epoch 40 by mistake) | 31.58% | 23.15% | ~45.1% | bb 0.4 / ff 0: +0.2 (flat; bb 0.8 / ff 0.05 = -0.24) | thresh 1.0 / 0.75 / min: +1.16 (1.0 / 1.0: +1.41, but 1.2 / 1.0: -1.33 -> alpha 1.0 unstable). Pair precision / recall at 1.0: 62.3% / 57.2% |

| 2026-12-09 | xdir epoch 75 (final best; quick-check 29.0%) vs dev epoch 75 (32.27% / 23.67% / ~46.0%) | 33.10% (+0.83) | 22.96% (-0.7) | ~49.3% (+3.3) | bb 0.8 / ff 0.2: +0.98 (34.09%); bb 0.8 / ff 0.1: +0.72; 'after' worse again | on bb 0.8 / ff 0.1 (33.83%): thresh 1.0 / 0.75 / min +1.31 -> **35.14%** (dev e75 full stack: 34.02%) |

Final xdir (epoch 75 vs epoch 75): +0.8 overall, all of it from the non-signal classes (+3.3); signals slightly
down. Cross-direction pairs help 3D objects (other side visible) more than flat signs.

Earlier note (epoch 30 checkpoint): cross-direction training is a tie overall (-0.4): signals +0.5, non-signals about -1.8 (199 queries, noisy).
The facing penalty adds almost nothing on this model (it may have learned part of the front<->back mapping itself);
gallery clustering still helps.

### Per-class input shapes + single-class batches (dinov3_A_dev_cs_xdir, with xdir, URBAM_SPLITS train)
INPUT.CLASS_SIZES crosswalk 128x512, rubbishbins 320x192; DATALOADER.CLASS_BATCHES; best epoch 80.
Full pipeline on UrbAM (s224/256/320 + flip, CA-Jaccard; facing + clustering as noted):

| Model | Facing | Clustering | Overall | Container (91) | Crosswalk (88) | Bins (20) | Signals (318) |
|---|---|---|---|---|---|---|---|
| xdir dev e75 | 0.8 / 0.1 | 1.0 / 0.75 / min | **35.14%** | 63.4% | 38.6% | 52.0% | 25.0% |
| cs_xdir dev e80 | 0.4 / 0.2 | 0.8 / 0.75 / min | 33.83% | 62.2% | **43.6%** | 39.6% | 22.6% |
| cs_xdir, no facing / clustering | - | - | 32.62% | 60.5% | 40.9% | 39.9% | 21.9% |
| cs_xdir, NECK_FEAT before, none | - | - | 31.75% | 58.1% | 41.8% | 41.8% | 20.8% |

Crosswalk shape works (+5.0), but signals -2.4 (same square shape -> single-class batches?) and bins -12 (only 20
queries, noisy; the 320x192 shape or the batches) -> -1.3 overall. NECK_FEAT before is worse (keep 'after').

### Per-class ensemble on UrbAM (ensemble_sweep.py, dev models, each with its own tuned post-processing)
| Model | Overall | Container | Crosswalk | Bins | Signals |
|---|---|---|---|---|---|
| dev e75 | 34.02% | 58.1% | 36.0% | 51.5% | 25.5% |
| xdir dev e75 | 35.14% | 63.4% | 38.6% | 52.0% | 25.0% |
| cs_xdir dev e80 | 33.83% | 62.2% | 43.6% | 39.6% | 22.6% |
| plain average of the 3 | 35.04% | 62.4% | 41.2% | 51.0% | 24.5% |
| best weights per class (optimistic) | 36.67% | 63.4% | 43.8% | 54.3% | 25.9% |

The class-shape model wins crosswalks clearly (best combos give it most of the weight); elsewhere it hurts or adds
nothing. Kaggle choice: crosswalk:1,1,2, default:1,1,0 (= the 0.13274 ensemble everywhere except crosswalks).

### Signal shape penalty (shape_probe.py + shape_sweep.py, 2026-12-12)
300 hand-labelled train signals (89 square, 64 circle, 53 rectangle, 25 multiple, 24 triangle, 11 inverted
triangle, 34 unclear). Penalty w * (1 - P(same shape)) for signal pairs, on top of the xdir dev e75 full stack.

- Diagnostic: true query-gallery signal pairs get the same predicted shape in only 72.0% (mean P(same) 0.28);
  the baseline's WRONG rank-1 answers have the same shape in 79.9% -> the model's mistakes are already same-shape
  lookalikes, and the probe is not consistent across driving directions.
- Every weight hurts: w 0.05 -0.47, 0.1 -0.37, 0.2 -1.13, 1.6 -7.87. -> Dropped: the ReID features already
  encode the outline; shape carries no extra information.

Epoch 75 vs epoch 40 (same full pipeline, no penalty): 32.27% vs 31.95% -> 35 more epochs bought only +0.3 on
cross-direction validation: the model, not the schedule, is the limit.
