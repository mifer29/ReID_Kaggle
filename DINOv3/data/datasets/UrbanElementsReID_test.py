# encoding: utf-8
"""Kaggle Urban Elements ReID Challenge 2026 (URVAM) query / gallery (unlabelled).

Order is the row order of query.csv / test.csv, so gallery index i in the submission
is the i-th row of test.csv (same convention as the PAT baseline). Class labels are
read from query_classes.csv / test_classes.csv when present.
"""
import os.path as osp

from .bases import ImageDataset, check_root, read_split_annotations, resolve_image_dir
from ..datasets import DATASET_REGISTRY


@DATASET_REGISTRY.register()
class UrbanElementsReID_test(ImageDataset):

    def __init__(self, root="", cfg=None, **kwargs):
        check_root(root, "UrbanElementsReID_test", "Set DATASETS.ROOT_DIR to the Kaggle dataset folder.")
        self.dataset_dir = root
        query = self._load(root, "query")
        gallery = self._load(root, "test")
        super(UrbanElementsReID_test, self).__init__(query=query, gallery=gallery)

    @staticmethod
    def _load(root, split):
        records, _ = read_split_annotations(root, split, require_ids=False)
        img_dir = resolve_image_dir(root, split, records[0]["name"] if records else None)
        return [(osp.join(img_dir, r["name"]), -1, r["camid"], {"cls": r["cls"]}) for r in records]
