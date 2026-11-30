import logging
import sys

import torch
from torch.utils.data import DataLoader

from utils.logger import LOGGER_NAME
from .common import CommDataset
from .datasets import DATASET_REGISTRY
from .samplers import RandomIdentitySampler
from .transforms import build_transforms


def _num_workers(cfg):
    gettrace = getattr(sys, "gettrace", None)
    if gettrace is not None and gettrace():
        return 0  # running under a debugger
    return cfg.DATALOADER.NUM_WORKERS


def build_dataset(cfg, name):
    """Instantiate a registered dataset. UrbAM datasets read DATASETS.URBAM_ROOT_DIR, the rest ROOT_DIR."""
    cls = DATASET_REGISTRY.get(name)
    root = getattr(cfg.DATASETS, getattr(cls, "root_key", "ROOT_DIR"))
    return cls(root=root, cfg=cfg)


class ValSet(object):
    def __init__(self, name, query, gallery):
        self.name, self.query, self.gallery = name, query, gallery


def build_val_sets(cfg):
    logger = logging.getLogger(LOGGER_NAME)
    names = list(cfg.DATASETS.VAL)
    if cfg.DATASETS.VAL_HOLDOUT > 0 and "UrbanElementsReID_val" not in names:
        names.insert(0, "UrbanElementsReID_val")
    if "UrbAM_ReID_test" in names and "UrbAM_ReID" in cfg.DATASETS.TRAIN and \
            ({"query", "test"} & set(cfg.DATASETS.URBAM_SPLITS)):
        logger.warning("UrbAM_ReID_test is used for validation but its query/test splits are also in the "
                       "training data -> the validation numbers are meaningless")
    val_sets = []
    for name in names:
        ds = build_dataset(cfg, name)
        ds.show_test()
        val_sets.append(ValSet(name, ds.query, ds.gallery))
    return val_sets


def build_reid_train_loader(cfg):
    """Joint training loader over DATASETS.TRAIN. Returns (loader, num_classes)."""
    logger = logging.getLogger(LOGGER_NAME)
    items = []
    for name in cfg.DATASETS.TRAIN:
        ds = build_dataset(cfg, name)
        ds.show_train()
        items.extend(ds.train)
    if cfg.DATASETS.VAL_HOLDOUT > 0 and "UrbanElementsReID" not in cfg.DATASETS.TRAIN:
        logger.warning("DATASETS.VAL_HOLDOUT > 0 but UrbanElementsReID is not a training dataset")

    if cfg.DATASETS.FLIP_AS_NEW_ID:
        if cfg.INPUT.DO_FLIP:
            raise ValueError("DATASETS.FLIP_AS_NEW_ID needs INPUT.DO_FLIP False: a random flip would turn an "
                             "image into its own 'flipped identity' and make the labels contradictory")
        flipped =[(p, "{}_hflip".format(pid), cam, dict(info, flip=True)) for (p, pid, cam, info) in items]
        items = items + flipped
        logger.info("FLIP_AS_NEW_ID: added {} h-flipped images as new identities".format(len(flipped)))

    train_set = CommDataset(items, build_transforms(cfg, is_train=True), relabel=True)
    logger.info("Training set: {} images, {} identities".format(len(train_set), train_set.num_classes))

    sampler = RandomIdentitySampler(items, cfg.SOLVER.IMS_PER_BATCH, cfg.DATALOADER.NUM_INSTANCE)
    batch_sampler = torch.utils.data.sampler.BatchSampler(sampler, cfg.SOLVER.IMS_PER_BATCH, drop_last=True)
    num_workers = _num_workers(cfg)
    loader = DataLoader(train_set, batch_sampler=batch_sampler, num_workers=num_workers,
                        pin_memory=torch.cuda.is_available(), persistent_workers=num_workers > 0)
    return loader, train_set.num_classes


def build_test_loader(cfg, items, size=None, flip=False):
    """Sequential loader over (img_path, pid, camid, info) items for feature extraction."""
    test_set = CommDataset(items, build_transforms(cfg, is_train=False, size=size),
                           relabel=False, force_flip=flip)
    return DataLoader(test_set, batch_size=cfg.TEST.IMS_PER_BATCH, shuffle=False,
                      num_workers=_num_workers(cfg), pin_memory=torch.cuda.is_available())
