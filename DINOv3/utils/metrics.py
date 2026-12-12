import numpy as np


def eval_func(distmat, q_pids, g_pids, q_camids, g_camids, max_rank=50):
    """Market-1501 style mAP / CMC (same protocol as the PAT code).

    For each query, gallery images with the same identity AND the same camera are
    discarded (this also removes the query itself when query and gallery overlap).
    Queries without any valid match are skipped.
    """
    q_pids = np.asarray(q_pids)
    g_pids = np.asarray(g_pids)
    q_camids = np.asarray(q_camids)
    g_camids = np.asarray(g_camids)
    num_q, num_g = distmat.shape
    max_rank = min(max_rank, num_g)
    indices = np.argsort(distmat, axis=1, kind="stable")
    matches = (g_pids[indices] == q_pids[:, np.newaxis]).astype(np.int32)

    all_cmc, all_AP = [], []
    for q_idx in range(num_q):
        order = indices[q_idx]
        remove = (g_pids[order] == q_pids[q_idx]) & (g_camids[order] == q_camids[q_idx])
        orig_cmc = matches[q_idx][np.invert(remove)]
        if not np.any(orig_cmc):
            continue
        cmc = orig_cmc.cumsum()
        cmc[cmc > 1] = 1
        cmc = cmc[:max_rank]
        if len(cmc) < max_rank:  # tiny gallery after junk removal
            cmc = np.pad(cmc, (0, max_rank - len(cmc)), mode="edge")
        all_cmc.append(cmc)

        num_rel = orig_cmc.sum()
        tmp_cmc = orig_cmc.cumsum() / (np.arange(len(orig_cmc)) + 1.0)
        all_AP.append((tmp_cmc * orig_cmc).sum() / num_rel)

    if not all_cmc:
        raise RuntimeError("No query has a valid match in the gallery (are the labels available?)")
    all_cmc = np.asarray(all_cmc, dtype=np.float32).sum(0) / len(all_cmc)
    return all_cmc, float(np.mean(all_AP))


def per_class_map(distmat, q_pids, g_pids, q_camids, g_camids, q_classes):
    """{class: (n_queries, mAP, R1)} over the queries of each class (canonical names). Classes whose queries
    have no match get NaN."""
    from data.class_sizes import canonical_class
    q_classes = np.asarray([str(canonical_class(c)) for c in q_classes])
    out = {}
    for c in sorted(set(q_classes)):
        m = q_classes == c
        try:
            cmc, mAP = eval_func(distmat[m], q_pids[m], g_pids, q_camids[m], g_camids)
            out[c] = (int(m.sum()), mAP, cmc[0])
        except RuntimeError:
            out[c] = (int(m.sum()), float("nan"), float("nan"))
    return out


def format_per_class(res):
    return " | ".join("{} ({}) {:.1%}".format(c, n, m) for c, (n, m, _) in res.items())
