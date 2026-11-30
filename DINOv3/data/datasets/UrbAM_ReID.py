# encoding: utf-8
"""External UrbAM-ReID dataset (Moral et al., ICIP 2024), folder DATASETS.URBAM_ROOT_DIR.

Expected layout (both annotation formats are auto-detected for every split):
    image_train/  image_query/  image_test/
    train.csv  query.csv  test.csv            columns: cameraID, imageName, objectID (+ optional Class)
or  train_label.xml  query_label.xml  test_label.xml   (<Item imageName=".." objectID=".." cameraID=".."/>)

UrbAM_ReID      -> TRAINING data: every split in DATASETS.URBAM_SPLITS. Identity spaces:
                   'train' ids and 'query'+'test' ids are kept apart (query/test share ids), and
                   none of them can collide with URVAM ids.
UrbAM_ReID_test -> labelled query/gallery for local evaluation. Only meaningful if the
                   query/test splits were NOT used for training.
"""
import logging
import os.path as osp

from utils.logger import LOGGER_NAME
from .bases import ImageDataset, check_root, read_split_annotations, resolve_image_dir
from ..datasets import DATASET_REGISTRY

ROOT_HINT = ("Download UrbAM-ReID and set DATASETS.URBAM_ROOT_DIR, or remove 'UrbAM_ReID' from "
             "DATASETS.TRAIN to train on the Kaggle data only.")


def _load_split(root, split, namespace):
    records, path = read_split_annotations(root, split, require_ids=True)
    img_dir = resolve_image_dir(root, split, records[0]["name"] if records else None)
    items = []
    for r in records:
        pid = r["pid"] if namespace is None else "{}_{}".format(namespace, r["pid"])
        items.append((osp.join(img_dir, r["name"]), pid, r["camid"], {"cls": r["cls"]}))
    logging.getLogger(LOGGER_NAME).info("  UrbAM-ReID '{}': {} images from {}".format(split, len(items), path))
    return items


@DATASET_REGISTRY.register()
class UrbAM_ReID(ImageDataset):
    root_key = "URBAM_ROOT_DIR"

    def __init__(self, root="", cfg=None, **kwargs):
        check_root(root, "UrbAM_ReID", ROOT_HINT)
        splits = tuple(cfg.DATASETS.URBAM_SPLITS) if cfg is not None else ("train", "query", "test")
        train = []
        for split in splits:
            namespace = "UrbAM_train" if split == "train" else "UrbAM_qt"
            train.extend(_load_split(root, split, namespace))
        super(UrbAM_ReID, self).__init__(train=train)


@DATASET_REGISTRY.register()
class UrbAM_ReID_test(ImageDataset):
    root_key = "URBAM_ROOT_DIR"

    def __init__(self, root="", cfg=None, **kwargs):
        check_root(root, "UrbAM_ReID_test", ROOT_HINT)
        query = _load_split(root, "query", None)
        gallery = _load_split(root, "test", None)
        super(UrbAM_ReID_test, self).__init__(query=query, gallery=gallery)
