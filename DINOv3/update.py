"""Generate the Kaggle submission (same command as the PAT baseline):

    python update.py --config_file config/UrbanElementsReID_test.yml --track results/dinov3_A/track

Writes
    <track>                    top-100 gallery indices per query (PAT format)
    <track>_submission.csv     file to upload to Kaggle
    <track>_dist.npy           final distance matrix (for ensemble.py)
    <track>_qf.npy, _gf.npy    L2-normalised query / gallery features
"""
import argparse
import os

import numpy as np

from config import cfg
from utils.logger import LOGGER_NAME, setup_logger

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DINOv3 ReID submission")
    parser.add_argument("--config_file", default="config/UrbanElementsReID_test.yml", help="path to config file",
                        type=str)
    parser.add_argument("opts", help="Modify config options using the command-line", default=None,
                        nargs=argparse.REMAINDER)
    parser.add_argument("--track", default="./results/track.txt", help="output path of the track file", type=str)
    args = parser.parse_args()

    if args.config_file != "":
        cfg.merge_from_file(args.config_file)
    cfg.merge_from_list(args.opts)
    cfg.freeze()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(cfg.MODEL.DEVICE_ID)

    from data import build_dataset
    from model import make_model
    from processor.dinov3_processor import extract_features
    from utils.postprocess import compute_distance, facing_inputs, shape_inputs
    from utils.submission import track_prefix, write_submission

    output_dir = os.path.join(cfg.LOG_ROOT, cfg.LOG_NAME)
    logger = setup_logger(LOGGER_NAME, output_dir, if_train=False)
    logger.info(args)
    logger.info("Running with config:\n{}".format(cfg))
    if cfg.TEST.FLIP_TTA and cfg.TEST.FLIP_QUERY:
        raise ValueError("TEST.FLIP_TTA (variant A) and TEST.FLIP_QUERY (variant B) are mutually exclusive")

    model = make_model(cfg, num_class=0, pretrained=False)
    model.load_param(cfg.TEST.WEIGHT)
    model.to(cfg.MODEL.DEVICE)

    dataset = build_dataset(cfg, cfg.DATASETS.TEST[0])
    dataset.show_test()
    logger.info("Scales {} | flip TTA {} | query-only flip {} | class filter {} (merge {}) | re-ranking {} | "
                "hub weight {} | camera norm {}".format(
                    list(cfg.TEST.SCALES) or list(cfg.INPUT.SIZE_TEST), cfg.TEST.FLIP_TTA, cfg.TEST.FLIP_QUERY,
                    cfg.TEST.CLASS_FILTER, list(cfg.TEST.CLASS_MERGE), cfg.TEST.RERANK, cfg.TEST.HUB_WEIGHT,
                    cfg.TEST.CAM_NORM))

    qf = extract_features(cfg, model, dataset.query, flip_images=cfg.TEST.FLIP_QUERY)
    gf = extract_features(cfg, model, dataset.gallery, flip_images=False)
    logger.info("Features: query {}, gallery {}".format(qf.shape, gf.shape))

    q_cams = np.asarray([it[2] for it in dataset.query])
    g_cams = np.asarray([it[2] for it in dataset.gallery])
    q_cls = [it[3].get("cls") for it in dataset.query]
    g_cls = [it[3].get("cls") for it in dataset.gallery]
    q_pb, g_pb, q_cls, g_cls = facing_inputs(cfg, cfg.DATASETS.TEST[0], [it[0] for it in dataset.query],
                                             [it[0] for it in dataset.gallery], q_cls, g_cls, logger)
    q_sh, g_sh = shape_inputs(cfg, cfg.DATASETS.TEST[0], [it[0] for it in dataset.query],
                              [it[0] for it in dataset.gallery], logger)
    dist = compute_distance(cfg, qf, gf, q_cls, g_cls, q_cams, g_cams, logger=logger, q_pback=q_pb, g_pback=g_pb,
                            q_shape=q_sh, g_shape=g_sh)

    query_names = [os.path.basename(it[0]) for it in dataset.query]
    csv_path = write_submission(dist, query_names, args.track, topk=cfg.TEST.TOPK)
    prefix = track_prefix(args.track)
    np.save(prefix + "_dist.npy", dist)
    np.save(prefix + "_qf.npy", qf)
    np.save(prefix + "_gf.npy", gf)
    logger.info("Track file: {}".format(args.track))
    logger.info("Kaggle submission: {}".format(csv_path))
