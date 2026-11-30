import logging

import torch

from utils.logger import LOGGER_NAME

NO_WEIGHT_DECAY_KEYS = ("cls_token", "reg_token", "pos_embed", "fusion_logits")


def make_optimizer(cfg, model):
    """Trainable parameters only. No weight decay on biases, norm/scale vectors, tokens and the
    fusion logits. Parameters outside the backbone get BASE_LR * HEAD_LR_FACTOR.
    Each group stores 'lr_scale'; the scheduler sets lr = schedule(t) * lr_scale."""
    groups = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_head = not name.startswith("base.")
        no_wd = p.ndim <= 1 or name.endswith(".bias") or any(k in name for k in NO_WEIGHT_DECAY_KEYS)
        key = ("head" if is_head else "backbone") + ("_no_wd" if no_wd else "")
        if key not in groups:
            scale = cfg.SOLVER.HEAD_LR_FACTOR if is_head else 1.0
            groups[key] = {"params": [], "name": key, "lr_scale": scale,
                           "lr": cfg.SOLVER.BASE_LR * scale,
                           "weight_decay": 0.0 if no_wd else cfg.SOLVER.WEIGHT_DECAY}
        groups[key]["params"].append(p)
    param_groups = list(groups.values())

    logger = logging.getLogger(LOGGER_NAME)
    for g in param_groups:
        logger.info("  param group {:16s}: {:7.2f}M params, lr x{}, wd {}".format(
            g["name"], sum(p.numel() for p in g["params"]) / 1e6, g["lr_scale"], g["weight_decay"]))

    name = cfg.SOLVER.OPTIMIZER_NAME.lower()
    if name == "adamw":
        return torch.optim.AdamW(param_groups, lr=cfg.SOLVER.BASE_LR, betas=(0.9, 0.999))
    if name == "sgd":
        return torch.optim.SGD(param_groups, lr=cfg.SOLVER.BASE_LR, momentum=cfg.SOLVER.MOMENTUM)
    if name == "adam":
        return torch.optim.Adam(param_groups, lr=cfg.SOLVER.BASE_LR)
    raise ValueError("Unknown SOLVER.OPTIMIZER_NAME '{}'".format(cfg.SOLVER.OPTIMIZER_NAME))
