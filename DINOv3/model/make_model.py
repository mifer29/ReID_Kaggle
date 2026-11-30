"""DINOv3 ViT (timm) + multi-layer fusion + BNNeck for object ReID.

Forward pass (training):
  patch embed + cls/register tokens + RoPE       (frozen, torch.no_grad)
  blocks[0 : FREEZE_BLOCKS]                       (frozen, torch.no_grad, always eval mode)
  blocks[FREEZE_BLOCKS : depth]                   (trainable, gradient checkpointing)
  every block -> final LayerNorm -> mean of the patch tokens  => depth x [B, C]
  softmax(fusion_logits)-weighted sum                         => global_feat [B, C]
  BNNeck -> linear ID classifier
Losses: triplet on global_feat, label-smoothed CE on the classifier logits.
"""
import logging
import os
from contextlib import nullcontext

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from utils.logger import LOGGER_NAME


def weights_init_kaiming(m):
    classname = m.__class__.__name__
    if classname.find("Linear") != -1:
        nn.init.kaiming_normal_(m.weight, a=0, mode="fan_out")
        if m.bias is not None:
            nn.init.constant_(m.bias, 0.0)
    elif classname.find("BatchNorm") != -1:
        if m.affine:
            nn.init.constant_(m.weight, 1.0)
            nn.init.constant_(m.bias, 0.0)


def weights_init_classifier(m):
    if isinstance(m, nn.Linear):
        nn.init.normal_(m.weight, std=0.001)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0.0)


def _resolve_pretrained_file(path):
    if os.path.isdir(path):
        for fn in ("model.safetensors", "pytorch_model.bin", "model.pth"):
            if os.path.isfile(os.path.join(path, fn)):
                return os.path.join(path, fn)
        raise FileNotFoundError("No model.safetensors / pytorch_model.bin in '{}'".format(path))
    if os.path.isfile(path):
        return path
    raise FileNotFoundError("MODEL.PRETRAIN_PATH '{}' does not exist".format(path))


def create_backbone(cfg, pretrained):
    import timm
    logger = logging.getLogger(LOGGER_NAME)
    kwargs = dict(pretrained=pretrained, num_classes=0, drop_path_rate=cfg.MODEL.DROP_PATH,
                  dynamic_img_size=True)
    if pretrained and cfg.MODEL.PRETRAIN_PATH:
        f = _resolve_pretrained_file(cfg.MODEL.PRETRAIN_PATH)
        kwargs["pretrained_cfg_overlay"] = dict(file=f)
        logger.info("Loading pretrained backbone weights from {}".format(f))
    elif pretrained:
        logger.info("Loading pretrained backbone weights from the Hugging Face hub ({})".format(
            cfg.MODEL.TRANSFORMER_TYPE))
    base = timm.create_model(cfg.MODEL.TRANSFORMER_TYPE, **kwargs)
    if not (hasattr(base, "rope") and hasattr(base, "blocks") and hasattr(base, "_pos_embed")):
        raise ValueError("{} is not a timm Eva/DINOv3-style model".format(cfg.MODEL.TRANSFORMER_TYPE))
    if getattr(base, "rope_mixed", False):
        raise ValueError("Models with per-depth ('mixed') RoPE are not supported")
    return base


class DINOv3ReID(nn.Module):
    def __init__(self, cfg, num_classes, pretrained=True):
        super(DINOv3ReID, self).__init__()
        self.base = create_backbone(cfg, pretrained)
        self.depth = len(self.base.blocks)
        self.num_prefix_tokens = self.base.num_prefix_tokens
        self.in_planes = self.base.embed_dim
        self.freeze_blocks = max(0, min(cfg.MODEL.FREEZE_BLOCKS, self.depth))
        self.grad_ckpt = cfg.MODEL.GRAD_CKPT
        self.layer_fusion = cfg.MODEL.LAYER_FUSION
        self.feat_pool = cfg.MODEL.FEAT_POOL
        self.fusion_norm = cfg.MODEL.FUSION_NORM
        self.neck = cfg.MODEL.NECK
        self.neck_feat = cfg.TEST.NECK_FEAT
        assert self.feat_pool in ("mean", "cls"), "MODEL.FEAT_POOL must be 'mean' or 'cls'"

        if self.layer_fusion:
            # zeros -> uniform weights over all blocks at the start
            self.fusion_logits = nn.Parameter(torch.zeros(self.depth))

        self.num_classes = num_classes
        self.bottleneck = nn.BatchNorm1d(self.in_planes)
        self.bottleneck.bias.requires_grad_(False)
        self.bottleneck.apply(weights_init_kaiming)
        if num_classes > 0:
            self.classifier = nn.Linear(self.in_planes, num_classes, bias=False)
            self.classifier.apply(weights_init_classifier)
        else:
            self.classifier = None
        self._freeze()

    # ------------------------------------------------------------------ setup
    def _freeze(self):
        if self.freeze_blocks <= 0:
            return
        b = self.base
        frozen = [b.patch_embed, b.norm_pre] + list(b.blocks[:self.freeze_blocks])
        if isinstance(b.rope, nn.Module):
            frozen.append(b.rope)
        for m in frozen:
            for p in m.parameters():
                p.requires_grad_(False)
        for name in ("cls_token", "reg_token", "pos_embed"):
            t = getattr(b, name, None)
            if isinstance(t, nn.Parameter):
                t.requires_grad_(False)

    def train(self, mode=True):
        super(DINOv3ReID, self).train(mode)
        if self.freeze_blocks > 0:  # frozen part never uses dropout / drop-path
            self.base.patch_embed.eval()
            for blk in self.base.blocks[:self.freeze_blocks]:
                blk.eval()
        return self

    # ---------------------------------------------------------------- forward
    def _pool(self, x):
        if self.fusion_norm:
            x = self.base.norm(x)
        if self.feat_pool == "cls":
            return x[:, 0]
        return x[:, self.num_prefix_tokens:].mean(dim=1)

    def _block_and_pool(self, blk, x, rope):
        x = blk(x, rope=rope)
        return x, self._pool(x)

    def forward_features(self, x):
        b = self.base
        nf = self.freeze_blocks
        with torch.no_grad() if nf > 0 else nullcontext():
            x = b.patch_embed(x)
            x, rope = b._pos_embed(x)
            x = b.norm_pre(x)

        feats = []
        use_ckpt = self.grad_ckpt and self.training and torch.is_grad_enabled()
        for i, blk in enumerate(b.blocks):
            keep = self.layer_fusion or i == self.depth - 1
            if i < nf:
                # frozen: no activations stored; pooled features are constants for the loss
                with torch.no_grad():
                    x = blk(x, rope=rope)
                    f = self._pool(x) if keep else None
            elif use_ckpt:
                x, f = checkpoint(self._block_and_pool, blk, x, rope, use_reentrant=False)
            else:
                x = blk(x, rope=rope)
                f = self._pool(x) if keep else None
            if keep:
                feats.append(f)

        if self.layer_fusion:
            w = torch.softmax(self.fusion_logits.float(), dim=0)
            return (torch.stack(feats, dim=1).float() * w[None, :, None]).sum(dim=1)
        return feats[-1].float()

    def forward(self, x):
        global_feat = self.forward_features(x)
        feat = self.bottleneck(global_feat) if self.neck == "bnneck" else global_feat
        if self.training:
            if self.classifier is None:
                raise RuntimeError("Model built with num_classes=0 cannot be trained")
            return self.classifier(feat), global_feat
        return feat if self.neck_feat == "after" else global_feat

    # -------------------------------------------------------------- utilities
    def fusion_weights(self):
        if not self.layer_fusion:
            return None
        return torch.softmax(self.fusion_logits.detach().float(), dim=0).cpu().tolist()

    def load_param(self, trained_path):
        """Load trained ReID weights (classifier dropped: its size depends on the training ids)."""
        ckpt = torch.load(trained_path, map_location="cpu")
        state = ckpt
        if isinstance(ckpt, dict):
            for key in ("state_dict", "model"):
                if key in ckpt and isinstance(ckpt[key], dict):
                    state = ckpt[key]
                    break
        state = {(k[len("module."):] if k.startswith("module.") else k): v for k, v in state.items()}
        state = {k: v for k, v in state.items() if not k.startswith("classifier.")}
        missing, unexpected = self.load_state_dict(state, strict=False)
        missing = [k for k in missing if not k.startswith("classifier.")]
        if missing:
            raise RuntimeError("Missing keys when loading {} (architecture options must match the "
                               "training config): {}".format(trained_path, missing[:10]))
        if unexpected:
            logging.getLogger(LOGGER_NAME).warning("Unexpected keys ignored: {}".format(unexpected[:10]))
        logging.getLogger(LOGGER_NAME).info("Loaded trained model from {}".format(trained_path))

    def compute_num_params(self):
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        logging.getLogger(LOGGER_NAME).info(
            "Parameters: {:.1f}M total, {:.1f}M trainable ({} of {} blocks frozen)".format(
                total / 1e6, trainable / 1e6, self.freeze_blocks, self.depth))


def make_model(cfg, num_class, pretrained=None):
    """pretrained=None -> follow MODEL.PRETRAIN_CHOICE (set False at inference: weights come from TEST.WEIGHT)."""
    if pretrained is None:
        pretrained = cfg.MODEL.PRETRAIN_CHOICE == "imagenet"
    model = DINOv3ReID(cfg, num_class, pretrained=pretrained)
    model.compute_num_params()
    return model
