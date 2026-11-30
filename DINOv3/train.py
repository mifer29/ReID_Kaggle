import argparse
import os
import random

import numpy as np
import torch

from config import cfg
from utils.logger import LOGGER_NAME, setup_logger


def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DINOv3 ReID training")
    parser.add_argument("--config_file", default="config/UrbanElementsReID_train.yml", help="path to config file",
                        type=str)
    parser.add_argument("opts", help="Modify config options using the command-line", default=None,
                        nargs=argparse.REMAINDER)
    parser.add_argument("--local_rank", default=0, type=int)
    args = parser.parse_args()

    if args.config_file != "":
        cfg.merge_from_file(args.config_file)
    cfg.merge_from_list(args.opts)
    cfg.freeze()
    # must be set before CUDA is initialised
    os.environ["CUDA_VISIBLE_DEVICES"] = str(cfg.MODEL.DEVICE_ID)

    from data import build_reid_train_loader, build_val_sets
    from loss import build_loss
    from model import make_model
    from processor.dinov3_processor import do_train, make_grad_scaler, RESUME_FILE
    from solver import create_scheduler, make_optimizer

    set_seed(cfg.SOLVER.SEED)
    output_dir = os.path.join(cfg.LOG_ROOT, cfg.LOG_NAME)
    os.makedirs(output_dir, exist_ok=True)
    logger = setup_logger(LOGGER_NAME, output_dir, if_train=True)
    logger.info("=" * 80)
    logger.info("Saving model in the path: {}".format(output_dir))
    logger.info(args)
    if args.config_file != "":
        logger.info("Loaded configuration file {}".format(args.config_file))
    logger.info("Running with config:\n{}".format(cfg))
    with open(os.path.join(output_dir, "config.yaml"), "w") as f:
        f.write(cfg.dump())  # the exact config of this run, next to its checkpoints

    if cfg.TEST.FLIP_TTA and cfg.TEST.FLIP_QUERY:
        raise ValueError("TEST.FLIP_TTA (variant A) and TEST.FLIP_QUERY (variant B) are mutually exclusive")
    if str(cfg.MODEL.DEVICE).startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available (set MODEL.DEVICE cpu only for debugging)")

    train_loader, num_classes = build_reid_train_loader(cfg)
    val_sets = build_val_sets(cfg)
    model = make_model(cfg, num_class=num_classes)
    model.to(cfg.MODEL.DEVICE)  # before the optimizer, so a resumed optimizer state lands on the GPU
    loss_func = build_loss(cfg, num_classes=num_classes)
    optimizer = make_optimizer(cfg, model)
    scheduler = create_scheduler(cfg, optimizer)
    scaler = make_grad_scaler(cfg)

    start_epoch = 1
    if cfg.SOLVER.RESUME:
        state = torch.load(cfg.SOLVER.RESUME, map_location="cpu")
        model.load_state_dict(state["state_dict"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        start_epoch = state["epoch"] + 1
        logger.info("Resumed from {} (epoch {})".format(cfg.SOLVER.RESUME, state["epoch"]))
    elif os.path.exists(os.path.join(output_dir, RESUME_FILE)):
        logger.warning("{} exists in {}: an earlier run was interrupted. Add SOLVER.RESUME {} to continue it."
                       .format(RESUME_FILE, output_dir, os.path.join(output_dir, RESUME_FILE)))

    do_train(cfg, model, train_loader, val_sets, optimizer, scheduler, loss_func, scaler, start_epoch=start_epoch)
