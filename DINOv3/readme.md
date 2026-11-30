# DINOv3 ViT-L/16 for the Urban Elements ReID Challenge 2026

Same layout and same commands as the PAT baseline in the parent folder (`train.py`, `update.py`,
`test.py`, `evaluate_csv.py`, `config/*.yml`). Run everything from inside this folder.

Method: DINOv3 ViT-L/16 (`vit_large_patch16_dinov3.lvd1689m`, timm), blocks 1-12 frozen (run under
`torch.no_grad()`), blocks 13-24 trained with gradient checkpointing, softmax-weighted fusion of the
mean-pooled patch tokens of all 24 blocks, BNNeck + ID classifier, label-smoothed CE (x2) + batch-hard
triplet (margin 0.3), PK sampler 16x4, AdamW 5e-5 / wd 0.05, 10-epoch warm-up + cosine, 256x256 input,
FP16 autocast. Joint training on the Kaggle data (URVAM) + all splits of UrbAM-ReID.
Inference: multi-scale TTA, hard class filter, CA-Jaccard (or k-reciprocal) re-ranking per class.

Two variants (the ablation of the paper):

| | training | inference | configs |
|---|---|---|---|
| **A** winner-style | random h-flip | average original + flipped features | `UrbanElementsReID_train.yml` / `UrbanElementsReID_test.yml` |
| **B** direction-aware | no random flip; h-flipped copy of every image added as a NEW identity; half the epochs | flip the **query** images only, no averaging | `UrbanElementsReID_train_dirAware.yml` / `UrbanElementsReID_test_dirAware.yml` |

## 1) Environment
The `pat` conda environment of the baseline works; DINOv3 only needs a recent timm (>= 1.0.20). PAT only
uses `timm.data.random_erasing`, so upgrading timm does not break it.
```bash
conda activate pat
cd DINOv3
bash enviroments.sh
```

## 2) Pretrained weights
Nothing to do if the machine has internet: timm downloads `timm/vit_large_patch16_dinov3.lvd1689m`
(~1.2 GB, public, not gated) into `~/.cache/huggingface` the first time.
Offline: download `model.safetensors` from https://huggingface.co/timm/vit_large_patch16_dinov3.lvd1689m
and set `MODEL.PRETRAIN_PATH` to that file (or to the folder that contains it).

## 3) Data
Set the paths in the four `config/*.yml` files:
* `DATASETS.ROOT_DIR`: Kaggle dataset after `setup.sh` (`image_train/ image_query/ image_test/`,
  `train*.csv`, `query*.csv`, `test*.csv`). Class labels are read from the `*_classes.csv` files.
* `DATASETS.URBAM_ROOT_DIR`: UrbAM-ReID (`image_train/ image_query/ image_test/` plus either
  `train.csv/query.csv/test.csv` with an `objectID` column or `train_label.xml/query_label.xml/test_label.xml`;
  both formats are detected automatically). Its train ids and its query+test ids are kept as separate
  identities, and never mixed with Kaggle ids.
* No UrbAM-ReID yet? Train on the Kaggle data only by adding `DATASETS.TRAIN "('UrbanElementsReID',)"`
  to the command line.

The challenge query/test images are never used for training.

## 4) Train
```bash
python train.py --config_file "config/UrbanElementsReID_train.yml"            # variant A
python train.py --config_file "config/UrbanElementsReID_train_dirAware.yml"   # variant B
```
Outputs go to `models/<LOG_NAME>/` (`dinov3_A` or `dinov3_B`): `train_log.txt`, `config.yaml` (exact config of
the run) and `dinov3_reid_<epoch>.pth` (only the most recent one is kept, ~1.2 GB each;
`SOLVER.KEEP_CHECKPOINTS 0` keeps all). TensorBoard: `tensorboard --logdir tb_log`.

Check the first lines of the log: `peak GPU mem` (estimated 5-6 GB at batch 64, not yet measured on the
RTX 2080) and
`Epoch 1 done in X min ... ETA Y h`. If one epoch takes too long, lower `SOLVER.MAX_EPOCHS` (keep
`SOLVER.WARMUP_EPOCHS` and the A:B ratio of 2:1).

Interrupted run: start the same command again with `SOLVER.RESUME models/<LOG_NAME>/checkpoint_last.pth`
(saved every `CHECKPOINT_PERIOD` epochs, deleted when training finishes).

Any option can be changed on the command line, like in PAT:
```bash
python train.py --config_file config/UrbanElementsReID_train.yml SOLVER.MAX_EPOCHS 30 LOG_NAME dinov3_A_30ep
```

## 5) Inference (Kaggle submission)
```bash
python update.py --config_file "config/UrbanElementsReID_test.yml" --track "results/dinov3_A/track"
python update.py --config_file "config/UrbanElementsReID_test_dirAware.yml" --track "results/dinov3_B/track"
```
Set `TEST.WEIGHT` in the test config to the checkpoint to use (default: the last epoch of the training
config). Upload `results/.../track_submission.csv`. The same folder also gets `track` (PAT format),
`track_dist.npy` (final distances, for the ensemble) and `track_qf.npy / track_gf.npy` (features).

Ensemble of several runs (average of their final distance matrices; use the same re-ranking in all):
```bash
python ensemble.py --runs results/dinov3_A/track results/dinov3_B/track --track results/ensemble/track
```

## 6) Local evaluation
Kaggle's public leaderboard is the reference; local numbers are only a sanity check.
* Hold-out of the Kaggle training identities: train with `DATASETS.VAL_HOLDOUT 0.1` (10% of the ids are
  removed from training; query = their camera-3 images, gallery = cameras 1-2). Validation runs every
  `SOLVER.EVAL_PERIOD` epochs (single scale, no re-ranking) and the best epoch is saved as
  `dinov3_reid_best.pth`. Full pipeline on the same split:
  ```bash
  python test.py --config_file config/UrbanElementsReID_test.yml DATASETS.VAL_HOLDOUT 0.1 \
      DATASETS.TEST "('UrbanElementsReID_val',)" TEST.WEIGHT models/<run>/dinov3_reid_best.pth
  ```
  The hold-out queries are driven in the same direction as the gallery, so evaluate variant B models there
  with `TEST.FLIP_QUERY False` (query-only flip is meant for the reverse-direction Kaggle queries).
* UrbAM-ReID query/test (only if those splits were NOT used for training, i.e.
  `DATASETS.URBAM_SPLITS "('train',)"`): `test.py ... DATASETS.TEST "('UrbAM_ReID_test',)"`, or
  `update.py` with the same option followed by
  `python evaluate_csv.py --path <UrbAM folder> --track <track>_submission.csv`.

## 7) Switches for the ablation table
| option (command line) | effect |
|---|---|
| `MODEL.LAYER_FUSION False` | plain DINOv3: last block only (training + test configs) |
| `MODEL.FEAT_POOL cls` | CLS token instead of mean of patch tokens (training + test configs) |
| `MODEL.FREEZE_BLOCKS 12` | number of frozen blocks |
| `TEST.SCALES "[256]"` | single-scale inference (default `[224, 256, 320]`) |
| `TEST.FLIP_TTA` / `TEST.FLIP_QUERY` | variant A / variant B flip handling at inference |
| `TEST.RERANK none \| kreciprocal \| cajaccard` | re-ranking (`TEST.KR.*`, `TEST.CAJ.*` parameters) |
| `TEST.CLASS_FILTER False` | disable the hard class filter |
| `TEST.CLASS_MERGE "('Container+RubbishBins',)"` | filter with these two classes as one group: 24 training ids mix the two labels (1.9% of their images), and a mislabelled query loses all its matches under the strict filter |
| `TEST.HUB_WEIGHT 0.01` | hub-gallery suppression |
| `TEST.CAM_NORM True` | per-camera centroid normalisation |
| `MODEL.DROP_PATH 0.1`, `SOLVER.HEAD_LR_FACTOR 10` | optional regularisation / faster head learning (not in the reference recipe) |

Inference options do not need retraining: run `update.py` again with a different `--track`.
Log every submission (date, config, public score) in `experiments.md`.

## 8) Troubleshooting
* CUDA out of memory: check that `MODEL.GRAD_CKPT True` and `MODEL.FREEZE_BLOCKS 12`; lower
  `TEST.IMS_PER_BATCH` for inference. Keep `SOLVER.IMS_PER_BATCH 64` if possible (batch-hard triplet).
* `Non-finite loss` repeated: FP16 overflow. Try `SOLVER.GRAD_CLIP 1.0`, then `SOLVER.AMP False` (slower).
* YAML floats need a dot (`0.00005`, not `5e-5`), and `DEVICE_ID: ('0')` must stay in that form.
