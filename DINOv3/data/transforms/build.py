import torchvision.transforms as T


class ClassTransforms(object):
    """Training transform with one input shape per class (INPUT.CLASS_SIZES); CommDataset calls for_class."""

    def __init__(self, cfg):
        from ..class_sizes import canonical_class, parse_class_sizes, size_for
        self._canon = canonical_class
        self.default = build_transforms(cfg, is_train=True)
        self.by_class = {c: build_transforms(cfg, is_train=True, size=size_for(cfg, c, cfg.INPUT.SIZE_TRAIN))
                         for c in parse_class_sizes(cfg.INPUT.CLASS_SIZES)}

    def for_class(self, cls):
        return self.by_class.get(self._canon(cls), self.default)


def build_transforms(cfg, is_train=True, size=None):
    """Train: resize -> [h-flip] -> pad + random crop -> colour jitter -> tensor -> normalise
    -> random erasing.   Test: resize -> tensor -> normalise.
    size: [H, W] (default SIZE_TRAIN / SIZE_TEST, square)."""
    mean, std = list(cfg.INPUT.PIXEL_MEAN), list(cfg.INPUT.PIXEL_STD)
    bicubic = T.InterpolationMode.BICUBIC
    if not is_train:
        size = list(size or cfg.INPUT.SIZE_TEST)
        return T.Compose([T.Resize(size, interpolation=bicubic), T.ToTensor(), T.Normalize(mean, std)])

    size = list(size or cfg.INPUT.SIZE_TRAIN)
    res = [T.Resize(size, interpolation=bicubic)]
    if cfg.INPUT.DO_FLIP:
        res.append(T.RandomHorizontalFlip(p=cfg.INPUT.FLIP_PROB))
    if cfg.INPUT.DO_PAD:
        res.extend([T.Pad(cfg.INPUT.PADDING, padding_mode=cfg.INPUT.PADDING_MODE), T.RandomCrop(size)])
    cj = cfg.INPUT.CJ
    if cj.ENABLED:
        res.append(T.RandomApply([T.ColorJitter(cj.BRIGHTNESS, cj.CONTRAST, cj.SATURATION, cj.HUE)], p=cj.PROB))
    res.extend([T.ToTensor(), T.Normalize(mean, std)])
    if cfg.INPUT.REA.ENABLED:
        from timm.data.random_erasing import RandomErasing
        res.append(RandomErasing(probability=cfg.INPUT.REA.PROB, mode="pixel", max_count=1, device="cpu"))
    return T.Compose(res)
