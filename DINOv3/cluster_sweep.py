"""Grid search of gallery clustering (TEST.GCLUSTER.*) on a LABELLED set, on top of the normal pipeline.

Uses the feature cache written by facing_sweep.py (same --cache rule), so no GPU work if it exists. The base
distance (class filter, facing penalty from TEST.FACING_*, re-ranking) is computed once; each clustering
setting is applied on top of it.

    python cluster_sweep.py --config_file config/UrbanElementsReID_test.yml \
        TEST.WEIGHT models/dinov3_A_dev/sweep_40.pth TEST.FACING_FILE facing_pred.csv \
        TEST.FACING_BB <bb> TEST.FACING_FF <ff> TEST.FACING_STAGE <stage>

Prints, per threshold, how pure the gallery clusters are (pair precision: share of same-cluster pairs that are
the same object; pair recall: share of same-object pairs that end up in one cluster), then mAP for every
(thresh, alpha, agg), best first. The first row is the baseline without clustering.
"""
import argparse
import itertools
import os

import numpy as np

from config import cfg
from utils.logger import LOGGER_NAME, setup_logger


def floats(s):
    return [float(v) for v in s.split(",")]


def pair_stats(labels, ids):
    """Pairwise precision / recall of the clustering against the true identities."""
    same_c = labels[:, None] == labels[None, :]
    same_i = ids[:, None] == ids[None, :]
    off = ~np.eye(len(ids), dtype=bool)
    tp = (same_c & same_i & off).sum()
    prec = tp / max((same_c & off).sum(), 1)
    rec = tp / max((same_i & off).sum(), 1)
    return prec, rec


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="gallery clustering sweep")
    ap.add_argument("--config_file", default="config/UrbanElementsReID_test.yml")
    ap.add_argument("--dataset", default="UrbAM_ReID_test", help="labelled query/gallery set")
    ap.add_argument("--thresh", type=floats, default=floats("0.1,0.2,0.3,0.4,0.5,0.6,0.8"))
    ap.add_argument("--alpha", type=floats, default=floats("0.25,0.5,0.75,1.0"))
    ap.add_argument("--agg", default="min,mean")
    ap.add_argument("--linkage", default="average")
    ap.add_argument("--cache", default="", help="npz with query/gallery features (default: next to the weight)")
    ap.add_argument("--save_dist", default="",
                    help="save the final distance of the best setting (+ ids, cameras, classes) to this .npz, "
                         "input of ensemble_sweep.py. Give single --thresh/--alpha/--agg values to fix the setting")
    ap.add_argument("opts", nargs=argparse.REMAINDER, help="config overrides KEY VALUE ...")
    args = ap.parse_args()

    cfg.merge_from_file(args.config_file)
    cfg.merge_from_list(args.opts)
    cfg.freeze()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(cfg.MODEL.DEVICE_ID)
    if cfg.TEST.GCLUSTER.THRESH > 0:
        raise SystemExit("Leave TEST.GCLUSTER.THRESH at 0 here: the sweep applies the clustering itself")

    from data import build_dataset
    from utils.metrics import eval_func, format_per_class, per_class_map
    from utils.postprocess import (cache_tag, cluster_smooth, compute_distance, facing_inputs, gallery_clusters,
                                   shape_inputs)

    logger = setup_logger(LOGGER_NAME, os.path.join(cfg.LOG_ROOT, cfg.LOG_NAME), if_train=False)
    ds = build_dataset(cfg, args.dataset)
    if any(it[1] == -1 for it in ds.query):
        raise SystemExit("{} has no identity labels".format(args.dataset))

    cache = args.cache or os.path.splitext(cfg.TEST.WEIGHT)[0] + "_{}{}_feats.npz".format(args.dataset, cache_tag(cfg))
    if os.path.isfile(cache):
        z = np.load(cache)
        qf, gf = z["qf"], z["gf"]
        logger.info("Features from {}".format(cache))
    else:
        from model import make_model
        from processor.dinov3_processor import extract_features
        model = make_model(cfg, num_class=0, pretrained=False)
        model.load_param(cfg.TEST.WEIGHT)
        model.to(cfg.MODEL.DEVICE)
        qf = extract_features(cfg, model, ds.query, flip_images=cfg.TEST.FLIP_QUERY)
        gf = extract_features(cfg, model, ds.gallery, flip_images=False)
        np.savez(cache, qf=qf, gf=gf)
        logger.info("Features saved to {}".format(cache))

    q_cams = np.asarray([it[2] for it in ds.query])
    g_cams = np.asarray([it[2] for it in ds.gallery])
    q_cls = [it[3].get("cls") for it in ds.query]
    g_cls = [it[3].get("cls") for it in ds.gallery]
    q_pb, g_pb, q_cls, g_cls = facing_inputs(cfg, args.dataset, [it[0] for it in ds.query],
                                             [it[0] for it in ds.gallery], q_cls, g_cls, logger)
    lut = {p: i for i, p in enumerate(sorted({it[1] for it in ds.query} | {it[1] for it in ds.gallery}, key=str))}
    q_ids = np.asarray([lut[it[1]] for it in ds.query])
    g_ids = np.asarray([lut[it[1]] for it in ds.gallery])

    q_sh, g_sh = shape_inputs(cfg, args.dataset, [it[0] for it in ds.query], [it[0] for it in ds.gallery], logger)
    base = compute_distance(cfg, qf, gf, q_cls, g_cls, q_cams, g_cams, logger=logger, q_pback=q_pb, g_pback=g_pb,
                            q_shape=q_sh, g_shape=g_sh)
    cmc, m0 = eval_func(base, q_ids, g_ids, q_cams, g_cams)
    use_filter = cfg.TEST.CLASS_FILTER and None not in q_cls and None not in g_cls
    cls_for_clusters = g_cls if use_filter else [None] * len(gf)

    print("\ngallery clusters ({} linkage, {} images, {} objects):".format(args.linkage, len(gf), len(set(g_ids))))
    labels = {}
    for t in args.thresh:
        lab = gallery_clusters(gf, cls_for_clusters, t, args.linkage, cfg.TEST.CLASS_MERGE)
        labels[t] = lab
        sizes = np.bincount(lab)
        prec, rec = pair_stats(lab, g_ids)
        print("  thresh {:<4}  {:5d} clusters  largest {:4d}  pair precision {:.1%}  pair recall {:.1%}".format(
            t, len(sizes), int(sizes.max()), prec, rec), flush=True)

    results = [(m0, cmc[0], 0.0, 0.0, "-")]
    for t, a, agg in itertools.product(args.thresh, args.alpha, args.agg.split(",")):
        d = cluster_smooth(base, labels[t], a, agg)
        c, m = eval_func(d, q_ids, g_ids, q_cams, g_cams)
        results.append((m, c[0], t, a, agg))

    print("\nbaseline (no clustering): mAP {:.2%}  R1 {:.2%}".format(m0, cmc[0]))
    print("{:>6} {:>5} {:>5} | {:>7} {:>7} {:>8}".format("thresh", "alpha", "agg", "mAP", "R1", "d mAP"))
    ranked = sorted(results, key=lambda r: -r[0])
    for m, r1, t, a, agg in ranked[:15]:
        print("{:>6} {:>5} {:>5} | {:7.2%} {:7.2%} {:+8.2%}".format(t, a, agg, m, r1, m - m0))
    print("\nper-class mAP, baseline: " + format_per_class(per_class_map(base, q_ids, g_ids, q_cams, g_cams, q_cls)))
    _, _, t, a, agg = ranked[0]
    best = base
    if t:
        best = cluster_smooth(base, labels[t], a, agg)
        print("per-class mAP, best ({} / {} / {}): {}".format(t, a, agg, format_per_class(
            per_class_map(best, q_ids, g_ids, q_cams, g_cams, q_cls))))
    if args.save_dist:
        setting = "weight {} | facing {} / {} / {} | shape {} | clusters {} / {} / {}".format(
            cfg.TEST.WEIGHT, cfg.TEST.FACING_BB, cfg.TEST.FACING_FF, cfg.TEST.FACING_STAGE,
            cfg.TEST.SHAPE_W if cfg.TEST.SHAPE_FILE else 0, t, a, agg)
        np.savez(args.save_dist, dist=best.astype(np.float32), q_ids=q_ids, g_ids=g_ids, q_cams=q_cams,
                 g_cams=g_cams, q_cls=np.asarray([str(c) for c in q_cls]),
                 q_names=np.asarray([os.path.basename(it[0]) for it in ds.query]),
                 g_names=np.asarray([os.path.basename(it[0]) for it in ds.gallery]), setting=setting)
        print("saved the distance of the best setting ({}) to {}".format(setting, args.save_dist))
