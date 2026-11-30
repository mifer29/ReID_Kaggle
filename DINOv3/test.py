"""Local evaluation (mAP / CMC) with the full inference pipeline on LABELLED query/gallery sets.

    # hold-out URVAM identities (model trained with the same DATASETS.VAL_HOLDOUT and SOLVER.SEED)
    python test.py --config_file config/UrbanElementsReID_test.yml DATASETS.VAL_HOLDOUT 0.1 \
        DATASETS.TEST "('UrbanElementsReID_val',)" TEST.WEIGHT models/dev/dinov3_reid_60.pth

    # UrbAM-ReID query/test (only meaningful if they were NOT used for training)
    python test.py --config_file config/UrbanElementsReID_test.yml DATASETS.TEST "('UrbAM_ReID_test',)"

The Kaggle query/gallery is unlabelled: use update.py to make a submission.
"""
import argparse
import os

from config import cfg
from utils.logger import LOGGER_NAME, setup_logger

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DINOv3 ReID local evaluation")
    parser.add_argument("--config_file", default="config/UrbanElementsReID_test.yml", help="path to config file",
                        type=str)
    parser.add_argument("opts", help="Modify config options using the command-line", default=None,
                        nargs=argparse.REMAINDER)
    args = parser.parse_args()

    if args.config_file != "":
        cfg.merge_from_file(args.config_file)
    cfg.merge_from_list(args.opts)
    cfg.freeze()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(cfg.MODEL.DEVICE_ID)

    from data import build_dataset
    from data.build_DG_dataloader import ValSet
    from model import make_model
    from processor.dinov3_processor import evaluate

    output_dir = os.path.join(cfg.LOG_ROOT, cfg.LOG_NAME)
    logger = setup_logger(LOGGER_NAME, output_dir, if_train=False)
    logger.info(args)
    logger.info("Running with config:\n{}".format(cfg))

    model = make_model(cfg, num_class=0, pretrained=False)
    model.load_param(cfg.TEST.WEIGHT)
    model.to(cfg.MODEL.DEVICE)

    for name in cfg.DATASETS.TEST:
        ds = build_dataset(cfg, name)
        ds.show_test()
        if all(it[1] == -1 for it in ds.query):
            logger.warning("{} has no identity labels -> nothing to evaluate (use update.py)".format(name))
            continue
        evaluate(cfg, model, ValSet(name, ds.query, ds.gallery), full_pipeline=True, logger=logger)
