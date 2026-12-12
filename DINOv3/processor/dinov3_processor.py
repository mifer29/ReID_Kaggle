import glob
import logging
import os
import re
import time
from contextlib import nullcontext

import numpy as np
import torch
import torch.nn.functional as F

from data import build_test_loader
from data.class_sizes import group_by_size
from utils.logger import LOGGER_NAME
from utils.meter import AverageMeter
from utils.metrics import eval_func, format_per_class, per_class_map
from utils.postprocess import compute_distance, facing_inputs, shape_inputs

RESUME_FILE = "checkpoint_last.pth"


# --------------------------------------------------------------------------- helpers
def amp_enabled(cfg):
    return bool(cfg.SOLVER.AMP) and str(cfg.MODEL.DEVICE).startswith("cuda")


def autocast_ctx(cfg):
    if amp_enabled(cfg):
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return nullcontext()


def make_grad_scaler(cfg):
    enabled = amp_enabled(cfg)
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):  # torch < 2.3
        return torch.cuda.amp.GradScaler(enabled=enabled)


class _NoWriter(object):
    def add_scalar(self, *args, **kwargs):
        pass

    def close(self):
        pass


def make_writer(path):
    try:
        from torch.utils.tensorboard import SummaryWriter
        return SummaryWriter(path)
    except Exception:  # tensorboard not installed
        return _NoWriter()


def _gpu_mem_gb():
    if torch.cuda.is_available():
        return torch.cuda.max_memory_allocated() / 2 ** 30
    return 0.0


def save_weights(cfg, model, path, epoch):
    torch.save({"state_dict": model.state_dict(), "epoch": epoch, "cfg": cfg.dump()}, path)


def _prune_checkpoints(cfg, out_dir, logger):
    keep = cfg.SOLVER.KEEP_CHECKPOINTS
    if keep <= 0:
        return
    pat = re.compile(r"^{}_(\d+)\.pth$".format(re.escape(cfg.MODEL.NAME)))
    files = []
    for f in glob.glob(os.path.join(out_dir, cfg.MODEL.NAME + "_*.pth")):
        m = pat.match(os.path.basename(f))
        if m:
            files.append((int(m.group(1)), f))
    for _, f in sorted(files)[:-keep]:
        os.remove(f)
        logger.info("removed old checkpoint {}".format(f))


# --------------------------------------------------------------------------- inference
@torch.no_grad()
def extract_features(cfg, model, items, scales=None, flip_images=False, flip_tta=None):
    """L2-normalised features [N, C] (numpy) of the items, averaged over the test scales
    (and over original + h-flip if flip_tta). flip_images mirrors every input (query-only flip)."""
    device = cfg.MODEL.DEVICE
    model.eval()
    if scales is None:
        scales = list(cfg.TEST.SCALES) or [list(cfg.INPUT.SIZE_TEST)]
    flip_tta = cfg.TEST.FLIP_TTA if flip_tta is None else flip_tta
    total = None
    for s in scales:
        size = [int(s), int(s)] if isinstance(s, (int, float)) else [int(v) for v in s]
        feats = None
        # one input shape per class (INPUT.CLASS_SIZES); a single group when it is empty
        for g_size, idx in group_by_size(cfg, items, size):
            loader = build_test_loader(cfg, [items[i] for i in idx], size=g_size, flip=flip_images)
            chunks = []
            for batch in loader:
                img = batch["images"].to(device, non_blocking=True)
                with autocast_ctx(cfg):
                    f = F.normalize(model(img).float(), dim=1)
                    if flip_tta:
                        f = f + F.normalize(model(torch.flip(img, dims=[3])).float(), dim=1)
                chunks.append(F.normalize(f, dim=1).cpu())
            part = torch.cat(chunks, 0)
            if feats is None:
                feats = torch.zeros(len(items), part.shape[1])
            feats[torch.as_tensor(idx)] = part
        total = feats if total is None else total + feats
    return F.normalize(total, dim=1).numpy().astype(np.float32)


def _meta(items):
    pids = [it[1] for it in items]
    cams = np.asarray([it[2] for it in items])
    classes = [it[3].get("cls") for it in items]
    return pids, cams, classes


def evaluate(cfg, model, val_set, full_pipeline=False, logger=None):
    """mAP / CMC on a labelled query/gallery set.
    full_pipeline=False (used during training): single scale INPUT.SIZE_TEST, no flips, no
    re-ranking, class filter on. full_pipeline=True: same post-processing as update.py."""
    logger = logger or logging.getLogger(LOGGER_NAME + ".test")
    t0 = time.time()
    if full_pipeline:
        scales, flip_tta, flip_query, rerank, hub = None, cfg.TEST.FLIP_TTA, cfg.TEST.FLIP_QUERY, None, None
    else:
        scales, flip_tta, flip_query, rerank, hub = [list(cfg.INPUT.SIZE_TEST)], False, False, "none", 0.0
    qf = extract_features(cfg, model, val_set.query, scales, flip_images=flip_query, flip_tta=flip_tta)
    gf = extract_features(cfg, model, val_set.gallery, scales, flip_images=False, flip_tta=flip_tta)
    q_pids, q_cams, q_cls = _meta(val_set.query)
    g_pids, g_cams, g_cls = _meta(val_set.gallery)
    q_pb = g_pb = q_sh = g_sh = None
    if full_pipeline:
        q_pb, g_pb, q_cls, g_cls = facing_inputs(cfg, val_set.name, [it[0] for it in val_set.query],
                                                 [it[0] for it in val_set.gallery], q_cls, g_cls, logger)
        q_sh, g_sh = shape_inputs(cfg, val_set.name, [it[0] for it in val_set.query],
                                  [it[0] for it in val_set.gallery], logger)
    dist = compute_distance(cfg, qf, gf, q_cls, g_cls, q_cams, g_cams, rerank=rerank, hub_weight=hub,
                            logger=logger, verbose=full_pipeline, q_pback=q_pb, g_pback=g_pb,
                            q_shape=q_sh, g_shape=g_sh)
    # map identities to integers for the metric
    lut = {p: i for i, p in enumerate(sorted(set(q_pids) | set(g_pids), key=str))}
    q_ids, g_ids = np.asarray([lut[p] for p in q_pids]), np.asarray([lut[p] for p in g_pids])
    cmc, mAP = eval_func(dist, q_ids, g_ids, q_cams, g_cams)
    logger.info("Validation on {}: mAP {:.1%} | R1 {:.1%} | R5 {:.1%} | R10 {:.1%} ({:.0f}s)".format(
        val_set.name, mAP, cmc[0], cmc[min(4, len(cmc) - 1)], cmc[min(9, len(cmc) - 1)], time.time() - t0))
    if None not in q_cls:
        logger.info("  per class: " + format_per_class(per_class_map(dist, q_ids, g_ids, q_cams, g_cams, q_cls)))
    return cmc, mAP


# --------------------------------------------------------------------------- training
def do_train(cfg, model, train_loader, val_sets, optimizer, scheduler, loss_fn, scaler, start_epoch=1):
    logger = logging.getLogger(LOGGER_NAME + ".train")
    device = cfg.MODEL.DEVICE
    out_dir = os.path.join(cfg.LOG_ROOT, cfg.LOG_NAME)
    tb = make_writer(os.path.join(cfg.TB_LOG_ROOT, cfg.LOG_NAME))
    epochs = cfg.SOLVER.MAX_EPOCHS
    iters_per_epoch = len(train_loader)
    if cfg.SOLVER.MAX_ITERS_PER_EPOCH > 0:
        iters_per_epoch = min(iters_per_epoch, cfg.SOLVER.MAX_ITERS_PER_EPOCH)
    trainable = [p for p in model.parameters() if p.requires_grad]
    model.to(device)

    logger.info("Start training: epochs {}..{}, ~{} iterations/epoch, batch {}, AMP {}".format(
        start_epoch, epochs, iters_per_epoch, cfg.SOLVER.IMS_PER_BATCH, amp_enabled(cfg)))
    loss_meter, id_meter, tri_meter, acc_meter = AverageMeter(), AverageMeter(), AverageMeter(), AverageMeter()
    best_map, best_epoch = -1.0, 0
    bad_steps = 0
    train_start = time.time()

    for epoch in range(start_epoch, epochs + 1):
        for m in (loss_meter, id_meter, tri_meter, acc_meter):
            m.reset()
        model.train()
        t0 = time.time()
        n_done = 0
        for n_iter, batch in enumerate(train_loader):
            if cfg.SOLVER.MAX_ITERS_PER_EPOCH > 0 and n_iter >= cfg.SOLVER.MAX_ITERS_PER_EPOCH:
                break
            lr = scheduler.step(epoch - 1 + min(n_iter / max(iters_per_epoch, 1), 1.0))
            img = batch["images"].to(device, non_blocking=True)
            target = batch["targets"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with autocast_ctx(cfg):
                score, feat = model(img)
            loss, id_loss, tri_loss = loss_fn(score.float(), feat.float(), target, batch["camid"])

            if not torch.isfinite(loss):
                bad_steps += 1
                logger.warning("Non-finite loss at epoch {} iter {} (skipped, {} so far)".format(
                    epoch, n_iter + 1, bad_steps))
                if bad_steps >= 20:
                    raise RuntimeError("Loss keeps being NaN/inf. Try SOLVER.AMP False or a lower BASE_LR.")
                continue
            scaler.scale(loss).backward()
            if cfg.SOLVER.GRAD_CLIP > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable, cfg.SOLVER.GRAD_CLIP)
            scaler.step(optimizer)
            scaler.update()

            n = img.shape[0]
            acc = (score.detach().argmax(1) == target).float().mean().item()
            loss_meter.update(loss.item(), n)
            id_meter.update(id_loss.item(), n)
            tri_meter.update(tri_loss.item(), n)
            acc_meter.update(acc, 1)
            n_done += 1

            if (n_iter + 1) % cfg.SOLVER.LOG_PERIOD == 0 or (epoch == start_epoch and n_iter == 0):
                step = (epoch - 1) * iters_per_epoch + n_iter + 1
                logger.info("Epoch[{}] Iter[{}/{}] loss {:.3f} (id {:.3f}, tri {:.3f}) acc {:.3f} lr {:.2e} "
                            "| {:.2f}s/it | peak GPU mem {:.2f} GB".format(
                                epoch, n_iter + 1, iters_per_epoch, loss_meter.avg, id_meter.avg, tri_meter.avg,
                                acc_meter.avg, lr, (time.time() - t0) / (n_iter + 1), _gpu_mem_gb()))
                tb.add_scalar("train/loss", loss_meter.avg, step)
                tb.add_scalar("train/id_loss", id_meter.avg, step)
                tb.add_scalar("train/triplet_loss", tri_meter.avg, step)
                tb.add_scalar("train/acc", acc_meter.avg, step)
                tb.add_scalar("train/lr", lr, step)

        epoch_time = time.time() - t0
        remaining = (time.time() - train_start) / (epoch - start_epoch + 1) * (epochs - epoch)
        logger.info("Epoch {} done in {:.1f} min ({} iters, {:.1f} img/s). loss {:.3f} acc {:.3f}. "
                    "ETA {:.1f} h".format(epoch, epoch_time / 60, n_done,
                                          n_done * cfg.SOLVER.IMS_PER_BATCH / max(epoch_time, 1e-6),
                                          loss_meter.avg, acc_meter.avg, remaining / 3600))
        fw = model.fusion_weights()
        if fw is not None:
            logger.info("  layer-fusion weights: " + " ".join("{:.3f}".format(w) for w in fw))

        # ---- validation
        if val_sets and cfg.SOLVER.EVAL_PERIOD > 0 and (epoch % cfg.SOLVER.EVAL_PERIOD == 0 or epoch == epochs):
            for i, vs in enumerate(val_sets):
                cmc, mAP = evaluate(cfg, model, vs, full_pipeline=False, logger=logger)
                tb.add_scalar("val/{}/mAP".format(vs.name), mAP, epoch)
                tb.add_scalar("val/{}/Rank1".format(vs.name), cmc[0], epoch)
                if i == 0 and mAP > best_map:
                    best_map, best_epoch = mAP, epoch
                    save_weights(cfg, model, os.path.join(out_dir, cfg.MODEL.NAME + "_best.pth"), epoch)
                    logger.info("  new best mAP on {} -> {}_best.pth".format(vs.name, cfg.MODEL.NAME))
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # ---- checkpoints
        if epoch % cfg.SOLVER.CHECKPOINT_PERIOD == 0 or epoch == epochs:
            path = os.path.join(out_dir, "{}_{}.pth".format(cfg.MODEL.NAME, epoch))
            save_weights(cfg, model, path, epoch)
            logger.info("Saved {}".format(path))
            _prune_checkpoints(cfg, out_dir, logger)
            if epoch < epochs:
                torch.save({"state_dict": model.state_dict(), "optimizer": optimizer.state_dict(),
                            "scaler": scaler.state_dict(), "epoch": epoch, "cfg": cfg.dump()},
                           os.path.join(out_dir, RESUME_FILE))

    resume_path = os.path.join(out_dir, RESUME_FILE)
    if os.path.exists(resume_path):
        os.remove(resume_path)  # training finished, the resume state is no longer needed
    tb.close()
    final = os.path.join(out_dir, "{}_{}.pth".format(cfg.MODEL.NAME, epochs))
    logger.info("Training done in {:.1f} h. Final weights: {}".format((time.time() - train_start) / 3600, final))
    if best_epoch:
        logger.info("Best validation mAP {:.1%} at epoch {} ({}_best.pth)".format(best_map, best_epoch,
                                                                                 cfg.MODEL.NAME))
    return final
