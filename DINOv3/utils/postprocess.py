"""Training-free retrieval post-processing: class filter, signal facing penalty, re-ranking, hub suppression."""
import csv
import logging
import os.path as osp

import numpy as np

from .logger import LOGGER_NAME
from .re_ranking import re_ranking

# Added to every cross-class distance: those pairs always rank after all same-class ones
CROSS_CLASS_PENALTY = 1000.0


def l2_normalize(x):
    return x / np.clip(np.linalg.norm(x, axis=1, keepdims=True), 1e-12, None)


def pairwise_sqdist(a, b):
    """Squared Euclidean distance between L2-normalised features (= 2 - 2*cos)."""
    return np.clip(2.0 - 2.0 * (a @ b.T), 0.0, None).astype(np.float32)


def cache_tag(cfg):
    """Suffix for feature-cache files when the features depend on non-default test settings."""
    tag = ""
    if cfg.TEST.NECK_FEAT != "after":
        tag += "_neck" + cfg.TEST.NECK_FEAT
    if cfg.INPUT.CLASS_SIZES:
        tag += "_cs" + "-".join(str(s).replace(":", "").lower() for s in cfg.INPUT.CLASS_SIZES)
    return tag


def _clean_class(c):
    if c is None:
        return None
    c = str(c).strip().lower()
    return c or None


def class_groups(classes, merge=()):
    """Map class names to filter groups. merge=('Container+RubbishBins',) puts both in one group."""
    alias = {}
    for spec in merge:
        names = [n.strip().lower() for n in str(spec).split("+") if n.strip()]
        key = "+".join(sorted(names))
        for n in names:
            alias[n] = key
    out = []
    for c in classes:
        c = _clean_class(c)
        out.append(None if c is None else alias.get(c, c))
    return out


def camera_normalize(qf, gf, q_cams, g_cams):
    """Subtract the mean feature of each camera, then L2-normalise again."""
    feats = np.concatenate([qf, gf], 0)
    cams = np.concatenate([np.asarray(q_cams), np.asarray(g_cams)])
    out = feats.copy()
    for c in np.unique(cams):
        m = cams == c
        out[m] -= feats[m].mean(0, keepdims=True)
    out = l2_normalize(out)
    return out[:len(qf)], out[len(qf):]


def hub_suppression(dist, topk=100, weight=0.01):
    """D' = D + weight * z, z = z-score of how often each gallery image is in a top-k list."""
    n_g = dist.shape[1]
    k = min(int(topk), n_g)
    if weight == 0 or k >= n_g:
        return dist
    top = np.argpartition(dist, k - 1, axis=1)[:, :k]
    counts = np.bincount(top.ravel(), minlength=n_g).astype(np.float32)
    std = counts.std()
    if std < 1e-12:
        return dist
    z = (counts - counts.mean()) / std
    return dist + weight * z[None, :]


FACING_DATASETS = {"UrbanElementsReID_test": "kaggle", "UrbAM_ReID_test": "urbam"}


def facing_dataset_key(dataset_name):
    """Rows of the facing file that belong to a query/gallery set (None: the file does not cover it)."""
    return FACING_DATASETS.get(str(dataset_name))


def load_facing(path, dataset_key, q_names, g_names):
    """Read facing_probe.py output for one query/gallery set.

    Returns q_pback, g_pback (float arrays, NaN = not a signal / not in the file) and
    q_cls, g_cls (class per image from the file, None if missing)."""
    rows = {}
    with open(path) as fh:
        for r in csv.DictReader(fh):
            if r["dataset"] == dataset_key:
                rows[(r["split"], r["imageName"])] = r

    def get(split, names):
        p, c = np.full(len(names), np.nan, dtype=np.float32), []
        for i, n in enumerate(names):
            r = rows.get((split, osp.basename(n)))
            if r is not None and r["p_back"] != "":
                p[i] = float(r["p_back"])
            c.append(r["cls"] if r is not None and r["cls"] else None)
        return p, c

    q_p, q_c = get("query", q_names)
    g_p, g_c = get("test", g_names)
    if not len(rows):
        raise RuntimeError("No '{}' rows in facing file {}".format(dataset_key, path))
    return q_p, g_p, q_c, g_c


def facing_inputs(cfg, dataset_name, q_paths, g_paths, q_cls, g_cls, logger=None):
    """(q_pback, g_pback, q_cls, g_cls) for compute_distance. Without TEST.FACING_FILE: (None, None, q_cls, g_cls).
    Missing class labels (UrbAM) are filled in from the file's predicted classes."""
    if not cfg.TEST.FACING_FILE:
        return None, None, q_cls, g_cls
    logger = logger or logging.getLogger(LOGGER_NAME + ".test")
    key = facing_dataset_key(dataset_name)
    if key is None:
        logger.warning("Facing file has no rows for '{}' -> facing penalty off".format(dataset_name))
        return None, None, q_cls, g_cls
    q_p, g_p, q_c, g_c = load_facing(cfg.TEST.FACING_FILE, key, q_paths, g_paths)
    n_fill = sum(1 for a in list(q_cls) + list(g_cls) if a is None)
    q_cls = [a if a is not None else b for a, b in zip(q_cls, q_c)]
    g_cls = [a if a is not None else b for a, b in zip(g_cls, g_c)]
    logger.info("Facing file {} ('{}' rows): {}/{} query and {}/{} gallery signals{}".format(
        cfg.TEST.FACING_FILE, key, int((~np.isnan(q_p)).sum()), len(q_p), int((~np.isnan(g_p)).sum()),
        len(g_p), ", {} missing class labels filled in".format(n_fill) if n_fill else ""))
    return q_p, g_p, q_cls, g_cls


def load_shape(path, dataset_key, q_names, g_names):
    """shape_probe.py output for one query/gallery set -> (q_P, g_P, shape names); rows of NaN = no prediction."""
    with open(path) as fh:
        reader = csv.DictReader(fh)
        cols = [c for c in reader.fieldnames if c.startswith("p_")]
        rows = {(r["split"], r["imageName"]): r for r in reader if r["dataset"] == dataset_key}
    if not rows:
        raise RuntimeError("No '{}' rows in shape file {}".format(dataset_key, path))

    def get(split, names):
        out = np.full((len(names), len(cols)), np.nan, dtype=np.float32)
        for i, n in enumerate(names):
            r = rows.get((split, osp.basename(n)))
            if r is not None:
                out[i] = [float(r[c]) for c in cols]
        return out

    return get("query", q_names), get("test", g_names), [c[2:] for c in cols]


def shape_inputs(cfg, dataset_name, q_paths, g_paths, logger=None):
    """(q_P, g_P) for compute_distance, or (None, None) without TEST.SHAPE_FILE / for an uncovered dataset."""
    if not cfg.TEST.SHAPE_FILE:
        return None, None
    logger = logger or logging.getLogger(LOGGER_NAME + ".test")
    key = facing_dataset_key(dataset_name)
    if key is None:
        logger.warning("Shape file has no rows for '{}' -> shape penalty off".format(dataset_name))
        return None, None
    q_P, g_P, names = load_shape(cfg.TEST.SHAPE_FILE, key, q_paths, g_paths)
    logger.info("Shape file {} ('{}' rows, shapes {}): {}/{} query and {}/{} gallery signals".format(
        cfg.TEST.SHAPE_FILE, key, names, int((~np.isnan(q_P[:, 0])).sum()), len(q_P),
        int((~np.isnan(g_P[:, 0])).sum()), len(g_P)))
    return q_P, g_P


def shape_penalty(q_P, g_P, w):
    """w * (1 - P(same shape)); 0 unless both images have a shape prediction."""
    q_ok, g_ok = ~np.isnan(q_P[:, 0]), ~np.isnan(g_P[:, 0])
    same = np.nan_to_num(q_P) @ np.nan_to_num(g_P).T
    return (w * (1.0 - same) * (q_ok[:, None] & g_ok[None, :])).astype(np.float32)


def facing_penalty(q_pback, g_pback, bb, ff):
    """bb * p_back(q) p_back(g) + ff * (1-p_back(q)) (1-p_back(g)); 0 unless both are signals."""
    q = np.nan_to_num(q_pback, nan=0.0)[:, None]
    g = np.nan_to_num(g_pback, nan=0.0)[None, :]
    pen = bb * q * g + ff * (1.0 - q) * (1.0 - g)
    both = ~np.isnan(q_pback)[:, None] & ~np.isnan(g_pback)[None, :]
    return np.where(both, pen, 0.0).astype(np.float32)


def gallery_clusters(gf, g_classes, thresh, linkage="average", merge=()):
    """Cluster id per gallery image: agglomerative clustering of the features inside each class group,
    cut at linkage distance `thresh` (squared L2 of normalised features). Singletons get their own id."""
    from scipy.cluster.hierarchy import fcluster, linkage as hlinkage
    from scipy.spatial.distance import squareform
    groups = class_groups(g_classes, merge)
    groups = np.asarray(["all" if g is None else g for g in groups], dtype=object)
    labels = np.full(len(gf), -1, dtype=np.int64)
    next_id = 0
    for grp in sorted(set(groups.tolist())):
        gi = np.where(groups == grp)[0]
        if len(gi) == 1:
            labels[gi] = next_id
            next_id += 1
            continue
        d = pairwise_sqdist(gf[gi], gf[gi]).astype(np.float64)
        d = (d + d.T) / 2.0
        np.fill_diagonal(d, 0.0)
        lab = fcluster(hlinkage(squareform(d, checks=False), method=linkage), t=thresh, criterion="distance")
        labels[gi] = lab - 1 + next_id
        next_id += int(lab.max())
    return labels


def cluster_smooth(dist, labels, alpha, agg="min"):
    """D'(q, g) = (1 - alpha) D(q, g) + alpha * agg over the members g' of g's cluster of D(q, g')."""
    if alpha <= 0:
        return dist
    out = dist.copy()
    order = np.argsort(labels, kind="stable")
    bounds = np.flatnonzero(np.diff(labels[order])) + 1
    for cols in np.split(order, bounds):
        if len(cols) < 2:
            continue
        block = dist[:, cols]
        m = block.min(1, keepdims=True) if agg == "min" else block.mean(1, keepdims=True)
        out[:, cols] = (1.0 - alpha) * block + alpha * m
    return out


def _rerank_block(cfg, method, qf, gf, q_cams, g_cams, pen_before=None):
    q_g = pairwise_sqdist(qf, gf)
    if pen_before is not None:
        q_g = q_g + pen_before
    if method in ("none", "off", "false", "no", ""):
        return q_g
    q_q = pairwise_sqdist(qf, qf)
    g_g = pairwise_sqdist(gf, gf)
    if method in ("kreciprocal", "k-reciprocal", "kr"):
        return re_ranking(q_g, q_q, g_g, k1=cfg.TEST.KR.K1, k2=cfg.TEST.KR.K2,
                          lambda_value=cfg.TEST.KR.LAMBDA)
    if method in ("cajaccard", "ca-jaccard", "caj"):
        cams = np.concatenate([np.asarray(q_cams), np.asarray(g_cams)])
        c = cfg.TEST.CAJ
        return re_ranking(q_g, q_q, g_g, k2=c.K2, lambda_value=c.LAMBDA, cams=cams,
                          ckrnns=True, k1_intra=c.K1_INTRA, k1_inter=c.K1_INTER,
                          clqe=c.CLQE, k2_intra=c.K2_INTRA, k2_inter=c.K2_INTER)
    raise ValueError("Unknown TEST.RERANK '{}' (use none / kreciprocal / cajaccard)".format(method))


def compute_distance(cfg, qf, gf, q_classes, g_classes, q_cams, g_cams,
                     rerank=None, hub_weight=None, class_filter=None, logger=None, verbose=True,
                     q_pback=None, g_pback=None, facing_bb=None, facing_ff=None, facing_stage=None,
                     q_shape=None, g_shape=None, shape_w=None):
    """Final query-gallery distance matrix used for ranking.

    Re-ranking and hub suppression run independently inside every class group;
    cross-class pairs get CROSS_CLASS_PENALTY added to their plain distance.
    q_pback / g_pback (from load_facing) enable the signal facing penalty (TEST.FACING_*);
    q_shape / g_shape (from shape_inputs) the signal shape penalty (TEST.SHAPE_W), at the same stage.
    """
    logger = logger or logging.getLogger(LOGGER_NAME + ".test")
    method = str(cfg.TEST.RERANK if rerank is None else rerank).strip().lower()
    hub_weight = cfg.TEST.HUB_WEIGHT if hub_weight is None else hub_weight
    class_filter = cfg.TEST.CLASS_FILTER if class_filter is None else class_filter
    q_cams = np.asarray(q_cams)
    g_cams = np.asarray(g_cams)

    if cfg.TEST.CAM_NORM:
        qf, gf = camera_normalize(qf, gf, q_cams, g_cams)

    qg = class_groups(q_classes, cfg.TEST.CLASS_MERGE)
    gg = class_groups(g_classes, cfg.TEST.CLASS_MERGE)
    use_filter = bool(class_filter) and None not in qg and None not in gg
    if class_filter and not use_filter:
        logger.warning("Class labels are missing for some images -> class filter disabled")
    if not use_filter:
        qg = ["all"] * len(qf)
        gg = ["all"] * len(gf)
    qg = np.asarray(qg, dtype=object)
    gg = np.asarray(gg, dtype=object)

    bb = cfg.TEST.FACING_BB if facing_bb is None else facing_bb
    ff = cfg.TEST.FACING_FF if facing_ff is None else facing_ff
    stage = str(cfg.TEST.FACING_STAGE if facing_stage is None else facing_stage).strip().lower()
    if stage not in ("before", "after", "both"):
        raise ValueError("Unknown TEST.FACING_STAGE '{}' (use before / after / both)".format(stage))
    pen = None
    if q_pback is not None and g_pback is not None and (bb or ff):
        pen = facing_penalty(q_pback, g_pback, bb, ff)
        if verbose:
            logger.info("  facing penalty: bb {} ff {} ({}), {} signal queries x {} signal gallery".format(
                bb, ff, stage, int((~np.isnan(q_pback)).sum()), int((~np.isnan(g_pback)).sum())))
    sw = cfg.TEST.SHAPE_W if shape_w is None else shape_w
    if q_shape is not None and g_shape is not None and sw:
        sp = shape_penalty(q_shape, g_shape, sw)
        pen = sp if pen is None else pen + sp
        if verbose:
            logger.info("  shape penalty: w {} ({})".format(sw, stage))

    final = pairwise_sqdist(qf, gf) + (CROSS_CLASS_PENALTY if use_filter else 0.0)
    if pen is not None:
        final = final + pen
    for grp in sorted(set(qg.tolist())):
        qi = np.where(qg == grp)[0]
        gi = np.where(gg == grp)[0]
        if len(gi) == 0:
            logger.warning("No gallery image of class '{}' -> its {} queries are ranked without "
                           "class filter".format(grp, len(qi)))
            continue
        p = None if pen is None else pen[np.ix_(qi, gi)]
        d = _rerank_block(cfg, method, qf[qi], gf[gi], q_cams[qi], g_cams[gi],
                          pen_before=p if stage in ("before", "both") else None)
        if p is not None and stage in ("after", "both"):
            d = d + p
        if hub_weight:
            d = hub_suppression(d, cfg.TEST.HUB_TOPK, hub_weight)
        final[np.ix_(qi, gi)] = d
        if verbose:
            logger.info("  group '{}': {} queries x {} gallery (re-ranking: {}, hub weight: {})".format(
                grp, len(qi), len(gi), method, hub_weight))
    gc = cfg.TEST.GCLUSTER
    if gc.THRESH > 0 and gc.ALPHA > 0:
        labels = gallery_clusters(gf, g_classes if use_filter else [None] * len(gf), gc.THRESH, gc.LINKAGE,
                                  cfg.TEST.CLASS_MERGE)
        final = cluster_smooth(final, labels, gc.ALPHA, gc.AGG)
        if verbose:
            sizes = np.bincount(labels)
            logger.info("  gallery clusters (thresh {}, {} linkage): {} clusters for {} images, {} in clusters of "
                        "2+, largest {} | alpha {} agg {}".format(gc.THRESH, gc.LINKAGE, len(sizes), len(gf),
                                                                  int(sizes[sizes > 1].sum()), int(sizes.max()),
                                                                  gc.ALPHA, gc.AGG))
    return final.astype(np.float32)
