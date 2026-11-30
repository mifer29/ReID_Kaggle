import math


class WarmupCosineLR(object):
    """Linear warm-up then cosine decay, evaluated at a fractional epoch t in [0, max_epochs]
    (stepped every iteration). lr(t) = BASE_LR * factor(t), applied as lr * group['lr_scale']."""

    def __init__(self, optimizer, base_lr, max_epochs, warmup_epochs, warmup_factor, min_lr_factor):
        self.optimizer = optimizer
        self.base_lr = base_lr
        self.max_epochs = max_epochs
        self.warmup_epochs = warmup_epochs
        self.warmup_factor = warmup_factor
        self.min_lr_factor = min_lr_factor

    def get_lr(self, t):
        if self.warmup_epochs > 0 and t < self.warmup_epochs:
            f = self.warmup_factor + (1.0 - self.warmup_factor) * t / self.warmup_epochs
        else:
            span = max(self.max_epochs - self.warmup_epochs, 1e-8)
            progress = min(max((t - self.warmup_epochs) / span, 0.0), 1.0)
            f = self.min_lr_factor + (1.0 - self.min_lr_factor) * 0.5 * (1.0 + math.cos(math.pi * progress))
        return self.base_lr * f

    def step(self, t):
        lr = self.get_lr(t)
        for g in self.optimizer.param_groups:
            g["lr"] = lr * g.get("lr_scale", 1.0)
        return lr


def create_scheduler(cfg, optimizer):
    return WarmupCosineLR(optimizer, cfg.SOLVER.BASE_LR, cfg.SOLVER.MAX_EPOCHS, cfg.SOLVER.WARMUP_EPOCHS,
                          cfg.SOLVER.WARMUP_FACTOR, cfg.SOLVER.MIN_LR_FACTOR)
