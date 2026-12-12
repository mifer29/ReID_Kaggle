"""Per-class input shapes (INPUT.CLASS_SIZES) and canonical class names.

Crosswalk crops are ~7x wider than tall (median 424x67 px) and bins are tall (W/H ~0.6), so resizing every
image to a square stretches them badly. With INPUT.CLASS_SIZES each class gets its own H x W (same token
budget, e.g. 128x512 = 256 patches like 256x256). One shape per batch: training uses single-class batches
(DATALOADER.CLASS_BATCHES), feature extraction groups the images by shape.
"""
from collections import Counter

# UrbAM and Kaggle spell some classes differently
_ALIAS = {"trafficsign": "trafficsignal"}
PATCH = 16


def canonical_class(c):
    if c is None:
        return None
    c = str(c).strip().lower()
    if not c:
        return None
    return _ALIAS.get(c, c)


def _round(v):
    return max(PATCH, int(round(v / float(PATCH))) * PATCH)


def parse_class_sizes(specs):
    """("crosswalk:128x512", ...) -> {"crosswalk": (128, 512)} (H, W)."""
    out = {}
    for spec in specs or ():
        try:
            name, hw = str(spec).split(":")
            h, w = (int(v) for v in hw.lower().split("x"))
        except ValueError:
            raise ValueError("INPUT.CLASS_SIZES entry '{}' is not 'class:HxW'".format(spec))
        out[canonical_class(name)] = (h, w)
    return out


def size_for(cfg, cls, size):
    """Input [H, W] for an image of class `cls` at the square/base test size `size` ([H, W])."""
    table = parse_class_sizes(cfg.INPUT.CLASS_SIZES)
    hw = table.get(canonical_class(cls))
    if hw is None:
        return [int(size[0]), int(size[1])]
    base_h, base_w = cfg.INPUT.SIZE_TRAIN
    return [_round(hw[0] * size[0] / float(base_h)), _round(hw[1] * size[1] / float(base_w))]


def group_by_size(cfg, items, size):
    """[(size, [indices])] of the (img_path, pid, camid, info) items at base size `size`."""
    groups = {}
    for i, it in enumerate(items):
        groups.setdefault(tuple(size_for(cfg, it[3].get("cls"), size)), []).append(i)
    return [(list(k), v) for k, v in groups.items()]


def pid_classes(items):
    """identity -> its majority canonical class (a few training ids mix Container / RubbishBins)."""
    votes = {}
    for it in items:
        votes.setdefault(it[1], Counter())[canonical_class(it[3].get("cls"))] += 1
    return {pid: c.most_common(1)[0][0] for pid, c in votes.items()}
