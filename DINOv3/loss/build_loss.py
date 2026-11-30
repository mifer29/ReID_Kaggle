import logging

import torch.nn.functional as F

from utils.logger import LOGGER_NAME
from .triplet_loss import TripletLoss


def build_loss(cfg, num_classes):
    """ID_LOSS_WEIGHT * CE(label smoothing) + TRIPLET_LOSS_WEIGHT * batch-hard triplet.

    Call it OUTSIDE autocast with float32 inputs: distances of large-norm features
    computed in fp16 lose too much precision.
    Returns loss_func(score, feat, target) -> (total, id_loss, triplet_loss).
    """
    logger = logging.getLogger(LOGGER_NAME)
    eps = cfg.MODEL.LABEL_SMOOTH_EPS if cfg.MODEL.IF_LABELSMOOTH == "on" else 0.0
    margin = None if cfg.MODEL.NO_MARGIN else cfg.SOLVER.MARGIN
    triplet = TripletLoss(margin)
    w_id, w_tri = cfg.MODEL.ID_LOSS_WEIGHT, cfg.MODEL.TRIPLET_LOSS_WEIGHT
    logger.info("Loss: {} x CE(label smoothing {}) + {} x triplet({}), {} classes".format(
        w_id, eps, w_tri, "soft margin" if margin is None else "margin {}".format(margin), num_classes))

    def loss_func(score, feat, target):
        id_loss = F.cross_entropy(score, target, label_smoothing=eps)
        tri_loss = triplet(feat, target)[0]
        return w_id * id_loss + w_tri * tri_loss, id_loss, tri_loss

    return loss_func
