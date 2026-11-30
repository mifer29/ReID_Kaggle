"""Training-free retrieval post-processing: class filter, re-ranking, hub suppression."""
import logging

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


def _rerank_block(cfg, method, qf, gf, q_cams, g_cams):
    q_g = pairwise_sqdist(qf, gf)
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
                     rerank=None, hub_weight=None, class_filter=None, logger=None, verbose=True):
    """Final query-gallery distance matrix used for ranking.

    Re-ranking and hub suppression run independently inside every class group;
    cross-class pairs get CROSS_CLASS_PENALTY added to their plain distance.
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

    final = pairwise_sqdist(qf, gf) + (CROSS_CLASS_PENALTY if use_filter else 0.0)
    for grp in sorted(set(qg.tolist())):
        qi = np.where(qg == grp)[0]
        gi = np.where(gg == grp)[0]
        if len(gi) == 0:
            logger.warning("No gallery image of class '{}' -> its {} queries are ranked without "
                           "class filter".format(grp, len(qi)))
            continue
        d = _rerank_block(cfg, method, qf[qi], gf[gi], q_cams[qi], g_cams[gi])
        if hub_weight:
            d = hub_suppression(d, cfg.TEST.HUB_TOPK, hub_weight)
        final[np.ix_(qi, gi)] = d
        if verbose:
            logger.info("  group '{}': {} queries x {} gallery (re-ranking: {}, hub weight: {})".format(
                grp, len(qi), len(gi), method, hub_weight))
    return final.astype(np.float32)
