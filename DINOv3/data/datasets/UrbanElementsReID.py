# encoding: utf-8
"""Kaggle Urban Elements ReID Challenge 2026 (URVAM) training split + optional local hold-out."""
import os.path as osp
import random

from .bases import ImageDataset, check_root, read_split_annotations, resolve_image_dir
from ..datasets import DATASET_REGISTRY

ROOT_HINT = "Set DATASETS.ROOT_DIR to the Kaggle dataset folder (image_train/, train.csv, ...)."


def load_urvam_train(root):
    check_root(root, "UrbanElementsReID", ROOT_HINT)
    records, _ = read_split_annotations(root, "train", require_ids=True)
    img_dir = resolve_image_dir(root, "train", records[0]["name"] if records else None)
    return [(osp.join(img_dir, r["name"]), "URVAM_" + r["pid"], r["camid"], {"cls": r["cls"]})
            for r in records]


def split_holdout(items, fraction, seed):
    """Hold out a random fraction of the identities (seeded). Returns (train_items, val_items)."""
    if fraction <= 0:
        return items, []
    pids = sorted({it[1] for it in items})
    n_val = max(1, int(round(fraction * len(pids))))
    val_pids = set(random.Random(seed).sample(pids, n_val))
    return [it for it in items if it[1] not in val_pids], [it for it in items if it[1] in val_pids]


@DATASET_REGISTRY.register()
class UrbanElementsReID(ImageDataset):
    """All labelled images of train.csv / train_classes.csv. Hold-out identities
    (DATASETS.VAL_HOLDOUT > 0) are removed from the training list."""

    def __init__(self, root="", cfg=None, **kwargs):
        self.dataset_dir = root
        train = load_urvam_train(root)
        if cfg is not None and cfg.DATASETS.VAL_HOLDOUT > 0:
            train, _ = split_holdout(train, cfg.DATASETS.VAL_HOLDOUT, cfg.SOLVER.SEED)
        super(UrbanElementsReID, self).__init__(train=train)


@DATASET_REGISTRY.register()
class UrbanElementsReID_val(ImageDataset):
    """Local validation built from the held-out URVAM identities (needs DATASETS.VAL_HOLDOUT > 0,
    same value and SOLVER.SEED as the training run).
    query = hold-out images of camera DATASETS.VAL_QUERY_CAM, gallery = the other cameras."""

    def __init__(self, root="", cfg=None, **kwargs):
        if cfg is None or cfg.DATASETS.VAL_HOLDOUT <= 0:
            raise RuntimeError("UrbanElementsReID_val needs DATASETS.VAL_HOLDOUT > 0")
        _, val = split_holdout(load_urvam_train(root), cfg.DATASETS.VAL_HOLDOUT, cfg.SOLVER.SEED)
        qcam = cfg.DATASETS.VAL_QUERY_CAM
        query = [it for it in val if it[2] == qcam]
        gallery = [it for it in val if it[2] != qcam]
        if not query or not gallery:
            raise RuntimeError("Hold-out split is empty on one side (query cam {})".format(qcam))
        super(UrbanElementsReID_val, self).__init__(query=query, gallery=gallery)
