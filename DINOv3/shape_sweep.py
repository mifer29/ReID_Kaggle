"""Grid search of the signal shape penalty (TEST.SHAPE_W) on a LABELLED set, on top of the full pipeline.

Everything else comes from the config / overrides (facing penalty, gallery clustering, class shapes), so this
measures what the shape penalty adds to the submission setup. Uses the same feature cache as facing_sweep.py.

    python shape_sweep.py --config_file config/UrbanElementsReID_test.yml \
        TEST.WEIGHT models/dinov3_A_dev_xdir/xdir_e75.pth \
        TEST.SHAPE_FILE shape_pred.csv TEST.FACING_FILE facing_pred.csv \
        TEST.FACING_BB 0.8 TEST.FACING_FF 0.1 TEST.FACING_STAGE before \
        TEST.GCLUSTER.THRESH 1.0 TEST.GCLUSTER.ALPHA 0.75 TEST.GCLUSTER.AGG min

First prints a diagnostic: how often a signal query and its TRUE gallery matches get the same predicted shape
(must be high, or the penalty removes right answers) versus the baseline's wrong rank-1 answers (the lower, the
more the penalty can fix). Then mAP for every weight, best first, with per-class numbers.
"""
import argparse
import os

import numpy as np

from config import cfg
from utils.logger import LOGGER_NAME, setup_logger


def floats(s):
    return [float(v) for v in s.split(",")]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="shape penalty sweep")
    ap.add_argument("--config_file", default="config/UrbanElementsReID_test.yml")
    ap.add_argument("--dataset", default="UrbAM_ReID_test", help="labelled query/gallery set")
    ap.add_argument("--w", type=floats, default=floats("0,0.05,0.1,0.2,0.4,0.8,1.6"), help="shape weights")
    ap.add_argument("--cache", default="", help="npz with query/gallery features (default: next to the weight)")
    ap.add_argument("opts", nargs=argparse.REMAINDER, help="config overrides KEY VALUE ...")
    args = ap.parse_args()

    cfg.merge_from_file(args.config_file)
    cfg.merge_from_list(args.opts)
    cfg.freeze()
    if not cfg.TEST.SHAPE_FILE:
        raise SystemExit("Set TEST.SHAPE_FILE (output of shape_probe.py)")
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

    q_paths, g_paths = [it[0] for it in ds.query], [it[0] for it in ds.gallery]
    q_cams = np.asarray([it[2] for it in ds.query])
    g_cams = np.asarray([it[2] for it in ds.gallery])
    q_cls = [it[3].get("cls") for it in ds.query]
    g_cls = [it[3].get("cls") for it in ds.gallery]
    q_pb, g_pb, q_cls, g_cls = facing_inputs(cfg, args.dataset, q_paths, g_paths, q_cls, g_cls, logger)
    q_sh, g_sh = shape_inputs(cfg, args.dataset, q_paths, g_paths, logger)
    if q_sh is None:
        raise SystemExit("No shape rows for {}".format(args.dataset))
    lut = {p: i for i, p in enumerate(sorted({it[1] for it in ds.query} | {it[1] for it in ds.gallery}, key=str))}
    q_ids = np.asarray([lut[it[1]] for it in ds.query])
    g_ids = np.asarray([lut[it[1]] for it in ds.gallery])
    q_has, g_has = ~np.isnan(q_sh[:, 0]), ~np.isnan(g_sh[:, 0])
    sig = q_has

    def run(w, verbose=False):
        return compute_distance(cfg, qf, gf, q_cls, g_cls, q_cams, g_cams, verbose=verbose, logger=logger,
                                q_pback=q_pb, g_pback=g_pb, q_shape=q_sh, g_shape=g_sh, shape_w=w)

    # ---- diagnostic: shape agreement of true pairs vs the baseline's wrong rank-1 answers
    base = run(0.0, verbose=True)
    same = np.nan_to_num(q_sh) @ np.nan_to_num(g_sh).T          # P(same shape)
    q_arg, g_arg = np.nan_to_num(q_sh).argmax(1), np.nan_to_num(g_sh).argmax(1)
    true_pair = (q_ids[:, None] == g_ids[None, :]) & q_has[:, None] & g_has[None, :]
    top1 = base.argmin(1)
    wrong = sig & (g_ids[top1] != q_ids) & g_has[top1]
    print("\ndiagnostic on {} signal queries:".format(int(sig.sum())))
    print("  true query-gallery signal pairs: {}  same predicted shape {:.1%}  mean P(same) {:.2f}".format(
        int(true_pair.sum()), (q_arg[:, None] == g_arg[None, :])[true_pair].mean(), same[true_pair].mean()))
    if wrong.any():
        print("  baseline rank-1 wrong for {} signal queries: their wrong answer has the same predicted shape "
              "in {:.1%}, mean P(same) {:.2f}".format(int(wrong.sum()), (q_arg[wrong] == g_arg[top1[wrong]]).mean(),
                                                       same[wrong, top1[wrong]].mean()))
    print("  -> the penalty can help if the first share is high and the second clearly lower")

    results = []
    for w in args.w:
        d = base if w == 0 else run(w)
        cmc, m = eval_func(d, q_ids, g_ids, q_cams, g_cams)
        _, ms = eval_func(d[sig], q_ids[sig], g_ids, q_cams[sig], g_cams)
        results.append((m, cmc[0], ms, w, per_class_map(d, q_ids, g_ids, q_cams, g_cams, q_cls)))
        print("  w {:<5}  mAP {:.2%}  signals {:.2%}".format(w, m, ms), flush=True)

    m0 = results[0][0]
    print("\n{:>6} | {:>7} {:>7} {:>8} | {:>7}".format("w", "mAP", "R1", "d mAP", "sig mAP"))
    for m, r1, ms, w, _ in sorted(results, key=lambda r: -r[0]):
        print("{:>6} | {:7.2%} {:7.2%} {:+8.2%} | {:7.2%}".format(w, m, r1, m - m0, ms))
    best = max(results, key=lambda r: r[0])
    print("\nper-class mAP, w 0: " + format_per_class(results[0][4]))
    print("per-class mAP, w {}: {}".format(best[3], format_per_class(best[4])))
