"""Grid search of the signal facing penalty (TEST.FACING_BB / FACING_FF / FACING_STAGE) on a LABELLED set.

Features are extracted once (same TTA as update.py), then every penalty setting is scored with the full
post-processing (class filter, re-ranking). Use UrbAM-ReID query/test with a model trained WITHOUT those
splits (DATASETS.URBAM_SPLITS "('train',)"):

    python facing_sweep.py --config_file config/UrbanElementsReID_test.yml \
        TEST.WEIGHT models/dinov3_A_dev/dinov3_reid_80.pth TEST.FACING_FILE facing_pred.csv

Prints mAP / R1 on all queries and on signal queries only, for every setting, best first. Setting
bb = ff = 0 is the baseline. Re-running with the same --cache skips feature extraction.
"""
import argparse
import itertools
import os

import numpy as np

from config import cfg
from utils.logger import LOGGER_NAME, setup_logger


def floats(s):
    return [float(v) for v in s.split(",")]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="facing penalty sweep")
    ap.add_argument("--config_file", default="config/UrbanElementsReID_test.yml")
    ap.add_argument("--dataset", default="UrbAM_ReID_test", help="labelled query/gallery set")
    ap.add_argument("--bb", type=floats, default=floats("0,0.1,0.2,0.4,0.8,1.6"), help="back-back weights")
    ap.add_argument("--ff", type=floats, default=floats("0,0.05,0.1,0.2,0.4"), help="front-front weights")
    ap.add_argument("--stages", default="before,after", help="comma list of before,after,both")
    ap.add_argument("--cache", default="", help="npz with query/gallery features (default: next to the weight)")
    ap.add_argument("opts", nargs=argparse.REMAINDER, help="config overrides KEY VALUE ...")
    args = ap.parse_args()

    cfg.merge_from_file(args.config_file)
    cfg.merge_from_list(args.opts)
    cfg.freeze()
    if not cfg.TEST.FACING_FILE:
        raise SystemExit("Set TEST.FACING_FILE (output of facing_probe.py)")
    os.environ["CUDA_VISIBLE_DEVICES"] = str(cfg.MODEL.DEVICE_ID)

    from data import build_dataset
    from utils.metrics import eval_func, format_per_class, per_class_map
    from utils.postprocess import cache_tag, compute_distance, facing_inputs, shape_inputs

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
    if q_pb is None:
        raise SystemExit("No facing rows for {}".format(args.dataset))
    lut = {p: i for i, p in enumerate(sorted({it[1] for it in ds.query} | {it[1] for it in ds.gallery}, key=str))}
    q_ids = np.asarray([lut[it[1]] for it in ds.query])
    g_ids = np.asarray([lut[it[1]] for it in ds.gallery])
    sig = ~np.isnan(q_pb)
    q_sh, g_sh = shape_inputs(cfg, args.dataset, [it[0] for it in ds.query], [it[0] for it in ds.gallery], logger)

    results = []
    settings = [(0.0, 0.0, "before")] + [(bb, ff, st) for st in args.stages.split(",")
                                        for bb, ff in itertools.product(args.bb, args.ff) if bb or ff]
    for i, (bb, ff, st) in enumerate(settings):
        dist = compute_distance(cfg, qf, gf, q_cls, g_cls, q_cams, g_cams, verbose=(i == 0), logger=logger,
                                q_pback=q_pb, g_pback=g_pb, facing_bb=bb, facing_ff=ff, facing_stage=st,
                                q_shape=q_sh, g_shape=g_sh)
        cmc, m_all = eval_func(dist, q_ids, g_ids, q_cams, g_cams)
        try:
            cmc_s, m_sig = eval_func(dist[sig], q_ids[sig], g_ids, q_cams[sig], g_cams)
            r1_sig = cmc_s[0]
        except RuntimeError:  # no signal query has a match
            m_sig = r1_sig = float("nan")
        results.append((m_all, cmc[0], m_sig, r1_sig, bb, ff, st, per_class_map(dist, q_ids, g_ids, q_cams, g_cams, q_cls)))
        print("  {:3d}/{}  bb {:<5} ff {:<5} {:6s}  mAP {:.2%}  signals {:.2%}".format(
            i + 1, len(settings), bb, ff, st, m_all, m_sig), flush=True)

    base = results[0]
    print("\n{} queries ({} signals). Baseline (no penalty): mAP {:.2%}  R1 {:.2%} | signals mAP {:.2%}  R1 {:.2%}"
          .format(len(q_ids), int(sig.sum()), base[0], base[1], base[2], base[3]))
    print("{:>6} {:>6} {:>7} | {:>7} {:>7} {:>8} | {:>7} {:>7}".format(
        "bb", "ff", "stage", "mAP", "R1", "d mAP", "sig mAP", "sig R1"))
    ranked = sorted(results, key=lambda r: -r[0])
    for m, r1, ms, r1s, bb, ff, st, _ in ranked[:15]:
        print("{:>6} {:>6} {:>7} | {:7.2%} {:7.2%} {:+8.2%} | {:7.2%} {:7.2%}".format(
            bb, ff, st, m, r1, m - base[0], ms, r1s))
    print("\nper-class mAP, baseline: " + format_per_class(base[7]))
    print("per-class mAP, best ({} / {} / {}): {}".format(ranked[0][4], ranked[0][5], ranked[0][6],
                                                           format_per_class(ranked[0][7])))
