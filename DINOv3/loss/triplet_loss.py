import torch
from torch import nn


def euclidean_dist(x, y):
    xx = x.pow(2).sum(1, keepdim=True)
    yy = y.pow(2).sum(1, keepdim=True).t()
    dist = xx + yy - 2.0 * torch.matmul(x, y.t())
    return dist.clamp(min=1e-12).sqrt()


def hard_example_mining(dist_mat, labels, dirs=None):
    """Hardest positive and hardest negative of every anchor (mask-based, no equal-K assumption).

    dirs (bool per sample, optional): cross-direction mining. An anchor that has a positive from the
    other direction in the batch takes its hardest positive among those only; other anchors are unchanged.
    """
    is_pos = labels.view(-1, 1).eq(labels.view(1, -1))
    is_neg = ~is_pos
    if dirs is not None:
        cross_pos = is_pos & dirs.view(-1, 1).ne(dirs.view(1, -1))
        has_cross = cross_pos.any(dim=1, keepdim=True)
        is_pos = torch.where(has_cross, cross_pos, is_pos)
    dist_ap = torch.where(is_pos, dist_mat, torch.full_like(dist_mat, float("-inf"))).max(dim=1)[0]
    dist_an = torch.where(is_neg, dist_mat, torch.full_like(dist_mat, float("inf"))).min(dim=1)[0]
    return dist_ap, dist_an


class TripletLoss(object):
    """Batch-hard triplet loss. margin=None -> soft margin."""

    def __init__(self, margin=None):
        self.margin = margin
        self.ranking_loss = nn.MarginRankingLoss(margin=margin) if margin is not None else nn.SoftMarginLoss()

    def __call__(self, global_feat, labels, dirs=None):
        dist_mat = euclidean_dist(global_feat, global_feat)
        dist_ap, dist_an = hard_example_mining(dist_mat, labels, dirs)
        y = torch.ones_like(dist_an)
        if self.margin is not None:
            loss = self.ranking_loss(dist_an, dist_ap, y)
        else:
            loss = self.ranking_loss(dist_an - dist_ap, y)
        return loss, dist_ap, dist_an
