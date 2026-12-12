"""Default configuration of the DINOv3 ReID pipeline.

Every option can be overridden from a YAML file (--config_file) or from the
command line as KEY VALUE pairs, exactly like in the PAT code, e.g.

    python train.py --config_file config/UrbanElementsReID_train.yml SOLVER.MAX_EPOCHS 40

YAML note: write small floats with a dot (0.00005 or 5.0e-5). PyYAML reads
"5e-5" as a string and yacs then raises a type-mismatch error.
"""
from yacs.config import CfgNode as CN

_C = CN()

# -----------------------------------------------------------------------------
# MODEL
# -----------------------------------------------------------------------------
_C.MODEL = CN()
_C.MODEL.DEVICE = "cuda"
# GPU index exported as CUDA_VISIBLE_DEVICES
_C.MODEL.DEVICE_ID = "0"
# Prefix of the checkpoint files (<NAME>_<epoch>.pth)
_C.MODEL.NAME = "dinov3_reid"
# timm model name of the backbone (needs timm >= 1.0.20)
_C.MODEL.TRANSFORMER_TYPE = "vit_large_patch16_dinov3.lvd1689m"
# 'imagenet': start from the pretrained DINOv3 weights. 'none': random init (debug only)
_C.MODEL.PRETRAIN_CHOICE = "imagenet"
# '' -> download the weights from the Hugging Face hub (cached in ~/.cache/huggingface).
# Otherwise: a local model.safetensors / pytorch_model.bin file, or a folder containing one.
_C.MODEL.PRETRAIN_PATH = ""
# Blocks counted from the input that stay frozen (run under torch.no_grad()).
# Patch embedding and cls/register tokens are frozen too when this is > 0.
_C.MODEL.FREEZE_BLOCKS = 12
# Gradient checkpointing for the trainable blocks
_C.MODEL.GRAD_CKPT = True
# Stochastic depth rate (timm linear schedule over all blocks; frozen blocks always run in eval mode)
_C.MODEL.DROP_PATH = 0.0
# Multi-layer fusion: softmax-weighted average of the pooled features of ALL blocks.
# False -> only the last block is used ("plain" DINOv3 baseline for the ablation).
_C.MODEL.LAYER_FUSION = True
# Token pooling of each layer: 'mean' (mean of the patch tokens) or 'cls'
_C.MODEL.FEAT_POOL = "mean"
# Apply the backbone's final LayerNorm to every layer's tokens before pooling
_C.MODEL.FUSION_NORM = True
# 'bnneck' (BNNeck before the ID classifier) or 'no'
_C.MODEL.NECK = "bnneck"
# Loss = ID_LOSS_WEIGHT * CE(label smoothing) + TRIPLET_LOSS_WEIGHT * batch-hard triplet
_C.MODEL.IF_LABELSMOOTH = "on"
_C.MODEL.LABEL_SMOOTH_EPS = 0.1
_C.MODEL.ID_LOSS_WEIGHT = 2.0
_C.MODEL.TRIPLET_LOSS_WEIGHT = 1.0
# True -> soft-margin triplet. False -> hard margin SOLVER.MARGIN
_C.MODEL.NO_MARGIN = False
# Cross-direction triplet: an anchor whose identity has an opposite-direction image in the batch takes its
# hardest positive among those images only (direction = camera DATALOADER.CROSS_DIR_CAM vs any other camera)
_C.MODEL.CROSS_DIR_TRIPLET = False

# -----------------------------------------------------------------------------
# INPUT
# -----------------------------------------------------------------------------
_C.INPUT = CN()
_C.INPUT.SIZE_TRAIN = [256, 256]
# Used for validation during training (update.py/test.py use TEST.SCALES when set)
_C.INPUT.SIZE_TEST = [256, 256]
# Per-class input shape "class:HxW", e.g. ("crosswalk:128x512", "rubbishbins:320x192"). Sizes are at the scale of
# SIZE_TRAIN (test scales multiply them by scale / SIZE_TRAIN) and are rounded to multiples of 16. Classes not
# listed (and images without a class) use the normal square size. Needs DATALOADER.CLASS_BATCHES for training.
# Class names are case-insensitive; UrbAM 'trafficsign' = Kaggle 'trafficsignal'.
_C.INPUT.CLASS_SIZES = ()
# DINOv3 was trained with ImageNet statistics
_C.INPUT.PIXEL_MEAN = [0.485, 0.456, 0.406]
_C.INPUT.PIXEL_STD = [0.229, 0.224, 0.225]
# Random horizontal flip. Variant A: True. Variant B (direction-aware): False
_C.INPUT.DO_FLIP = True
_C.INPUT.FLIP_PROB = 0.5
# Pad + random crop
_C.INPUT.DO_PAD = True
_C.INPUT.PADDING = 10
_C.INPUT.PADDING_MODE = "constant"
# Colour jitter (hue is off by default: the colour of a sign is part of its identity)
_C.INPUT.CJ = CN()
_C.INPUT.CJ.ENABLED = True
_C.INPUT.CJ.PROB = 0.5
_C.INPUT.CJ.BRIGHTNESS = 0.15
_C.INPUT.CJ.CONTRAST = 0.15
_C.INPUT.CJ.SATURATION = 0.1
_C.INPUT.CJ.HUE = 0.0
# Random erasing
_C.INPUT.REA = CN()
_C.INPUT.REA.ENABLED = True
_C.INPUT.REA.PROB = 0.5

# -----------------------------------------------------------------------------
# DATASETS
# -----------------------------------------------------------------------------
_C.DATASETS = CN()
# Training datasets (joint training, identity spaces kept separate)
_C.DATASETS.TRAIN = ("UrbanElementsReID", "UrbAM_ReID")
# Dataset used by update.py (submission) and test.py
_C.DATASETS.TEST = ("UrbanElementsReID_test",)
# Labelled query/gallery sets evaluated during training (e.g. ('UrbAM_ReID_test',)).
# 'UrbanElementsReID_val' is added automatically when VAL_HOLDOUT > 0.
_C.DATASETS.VAL = ()
# Kaggle (URVAM) dataset folder: image_train/, image_query/, image_test/, *.csv
_C.DATASETS.ROOT_DIR = "../data/Urban2026"
# External UrbAM-ReID dataset folder
_C.DATASETS.URBAM_ROOT_DIR = "../data/UrbAM-ReID"
# UrbAM-ReID splits used as TRAINING data (identities of 'train' and of 'query'+'test' are kept apart)
_C.DATASETS.URBAM_SPLITS = ("train", "query", "test")
# Variant B: add an h-flipped copy of every training image as a NEW identity
_C.DATASETS.FLIP_AS_NEW_ID = False
# Fraction of URVAM training identities held out for local validation (0 = train on everything)
_C.DATASETS.VAL_HOLDOUT = 0.0
# Camera used as query side of the hold-out validation (gallery = the other cameras)
_C.DATASETS.VAL_QUERY_CAM = 3

# -----------------------------------------------------------------------------
# DATALOADER
# -----------------------------------------------------------------------------
_C.DATALOADER = CN()
_C.DATALOADER.NUM_WORKERS = 8
# PK sampler: SOLVER.IMS_PER_BATCH / NUM_INSTANCE identities x NUM_INSTANCE images
_C.DATALOADER.NUM_INSTANCE = 4
# Camera id of the opposite driving direction (c004: the Kaggle and UrbAM query camera)
_C.DATALOADER.CROSS_DIR_CAM = 4
# Cross-direction sampler: identities with images from both directions get NUM_INSTANCE/2 images from each
# direction in every batch slot, and CROSS_DIR_REPEAT times as many slots per epoch (upsampling)
_C.DATALOADER.CROSS_DIR_SAMPLER = False
_C.DATALOADER.CROSS_DIR_REPEAT = 3
# Single-class batches: every PK batch holds identities of one object class only (all triplet negatives are
# same-class lookalikes). Required by INPUT.CLASS_SIZES (one input shape per batch). Works with both samplers.
_C.DATALOADER.CLASS_BATCHES = False

# -----------------------------------------------------------------------------
# SOLVER
# -----------------------------------------------------------------------------
_C.SOLVER = CN()
_C.SOLVER.OPTIMIZER_NAME = "AdamW"
_C.SOLVER.BASE_LR = 0.00005
# LR multiplier for the parts that are not in the backbone (layer-fusion weights, BNNeck, classifier)
_C.SOLVER.HEAD_LR_FACTOR = 1.0
_C.SOLVER.WEIGHT_DECAY = 0.05
_C.SOLVER.MOMENTUM = 0.9
_C.SOLVER.MAX_EPOCHS = 60
# Linear warm-up from WARMUP_FACTOR*BASE_LR, then cosine decay to MIN_LR_FACTOR*BASE_LR (per iteration)
_C.SOLVER.WARMUP_EPOCHS = 10
_C.SOLVER.WARMUP_FACTOR = 0.01
_C.SOLVER.MIN_LR_FACTOR = 0.01
# Triplet margin
_C.SOLVER.MARGIN = 0.3
_C.SOLVER.IMS_PER_BATCH = 64
# FP16 autocast + GradScaler (Turing GPUs have no BF16)
_C.SOLVER.AMP = True
# Gradient-norm clipping (0 = off)
_C.SOLVER.GRAD_CLIP = 0.0
# Save <NAME>_<epoch>.pth every CHECKPOINT_PERIOD epochs (and at the last epoch)
_C.SOLVER.CHECKPOINT_PERIOD = 10
# Number of most recent <NAME>_<epoch>.pth files kept on disk (0 = keep all; each is ~1.2 GB for ViT-L)
_C.SOLVER.KEEP_CHECKPOINTS = 1
_C.SOLVER.LOG_PERIOD = 50
# Validation every EVAL_PERIOD epochs (only if a validation set exists)
_C.SOLVER.EVAL_PERIOD = 5
_C.SOLVER.SEED = 1234
# Path to a checkpoint_last.pth written by an interrupted run, to resume it
_C.SOLVER.RESUME = ""
# Debug: cap the number of iterations per epoch (0 = no cap)
_C.SOLVER.MAX_ITERS_PER_EPOCH = 0

# -----------------------------------------------------------------------------
# TEST / INFERENCE
# -----------------------------------------------------------------------------
_C.TEST = CN()
_C.TEST.IMS_PER_BATCH = 128
# Trained weights used by test.py / update.py
_C.TEST.WEIGHT = ""
# Feature used for retrieval: 'after' (BNNeck output) or 'before'
_C.TEST.NECK_FEAT = "after"
# Multi-scale TTA: square input sizes whose L2-normalised features are averaged. [] -> INPUT.SIZE_TEST
_C.TEST.SCALES = []
# Variant A: average original + h-flipped features (query and gallery)
_C.TEST.FLIP_TTA = False
# Variant B: h-flip the QUERY images only (no averaging). Cannot be combined with FLIP_TTA
_C.TEST.FLIP_QUERY = False
# Hard class filter: a query is only matched against gallery images of its own class
_C.TEST.CLASS_FILTER = True
# Classes merged into one group for the filter, e.g. ('Container+RubbishBins',)
_C.TEST.CLASS_MERGE = ()
# Per-camera centroid normalisation of the features
_C.TEST.CAM_NORM = False
# Re-ranking: 'none', 'kreciprocal' or 'cajaccard' (run inside every class group)
_C.TEST.RERANK = "cajaccard"
# k-reciprocal re-ranking (Zhong et al., CVPR 2017)
_C.TEST.KR = CN()
_C.TEST.KR.K1 = 20
_C.TEST.KR.K2 = 6
_C.TEST.KR.LAMBDA = 0.3
# CA-Jaccard re-ranking (Chen et al., CVPR 2024): camera-aware k-reciprocal neighbours (CKRNNs)
_C.TEST.CAJ = CN()
_C.TEST.CAJ.K1_INTRA = 3
_C.TEST.CAJ.K1_INTER = 30
_C.TEST.CAJ.K2 = 5
_C.TEST.CAJ.LAMBDA = 0.1
# Camera-aware local query expansion (CLQE) instead of the plain one with K2
_C.TEST.CAJ.CLQE = False
_C.TEST.CAJ.K2_INTRA = 3
_C.TEST.CAJ.K2_INTER = 3
# Hub-gallery suppression: D' = D + HUB_WEIGHT * zscore(top-HUB_TOPK counts). 0 = off (try 0.01)
_C.TEST.HUB_WEIGHT = 0.0
_C.TEST.HUB_TOPK = 100
# Signal facing penalty (front/back of traffic signals, from facing_probe.py). '' = off.
# For signal pairs, D += FACING_BB * p_back(q) * p_back(g) + FACING_FF * (1-p_back(q)) * (1-p_back(g)).
# Also fills in missing class labels (UrbAM) from the file's predicted classes.
_C.TEST.FACING_FILE = ""
_C.TEST.FACING_BB = 0.0
_C.TEST.FACING_FF = 0.0
# 'before': add the penalty to the distances fed to re-ranking (changes the neighbour sets);
# 'after': add it to the re-ranked distances; 'both'
_C.TEST.FACING_STAGE = "before"
# Signal shape penalty (shape_probe.py output): for signal pairs, D += SHAPE_W * (1 - P(same shape)), with
# P(same shape) = sum over shapes of p_q(shape) * p_g(shape). Applied at the same stage as the facing penalty.
_C.TEST.SHAPE_FILE = ""
_C.TEST.SHAPE_W = 0.0
# Gallery clustering: group gallery images of the same object (agglomerative clustering of gallery features
# inside each class group), then pull every member's distance towards the cluster's best one:
#   D'(q, g) = (1 - ALPHA) * D(q, g) + ALPHA * AGG_{g' in cluster(g)} D(q, g')
# THRESH = linkage distance threshold in squared-L2 units of the L2-normalised features (2 - 2 cos). 0 = off.
_C.TEST.GCLUSTER = CN()
_C.TEST.GCLUSTER.THRESH = 0.0
_C.TEST.GCLUSTER.ALPHA = 0.5
_C.TEST.GCLUSTER.AGG = "min"            # 'min' | 'mean'
_C.TEST.GCLUSTER.LINKAGE = "average"    # scipy linkage: 'average' | 'complete' | 'single'
# Number of gallery indices written per query
_C.TEST.TOPK = 100

# -----------------------------------------------------------------------------
# Misc
# -----------------------------------------------------------------------------
# Checkpoints and logs go to LOG_ROOT/LOG_NAME, TensorBoard logs to TB_LOG_ROOT/LOG_NAME
_C.LOG_ROOT = "models/"
_C.TB_LOG_ROOT = "./tb_log/"
_C.LOG_NAME = "dinov3"
