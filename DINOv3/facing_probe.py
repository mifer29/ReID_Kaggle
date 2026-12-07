"""Front/back facing probe for traffic signals (input for the facing filter at retrieval).

Fits a logistic regression on frozen, pretrained DINOv3 features of the hand-labelled TRAIN signals
(facing_labels.csv from label_facing.py), reports its cross-validated accuracy, and predicts the facing
of every traffic-signal image in the Kaggle query/gallery and, optionally, in UrbAM-ReID query/test.
UrbAM has no class labels, so a second probe (4 classes, fitted on Kaggle train) first decides which
UrbAM images are signals.

    python facing_probe.py --root /media/DiscoLocal/MUDLAVSP/Miguel/Imagen/Urban2026 \
        --urbam_root /media/DiscoLocal/MUDLAVSP/Miguel/Imagen/UrbAM-ReID

Output (--out, default facing_pred.csv), one row per query/gallery image:
    dataset,split,imageName,cls,p_signal,p_back,facing
  cls      Kaggle: given class; UrbAM: predicted class
  p_back   probability that the image shows the back of the sign (empty for non-signals)
  facing   front | back | unclear (p_back between --lo and --hi) | na (not a signal)
The row order within each split is the annotation-file order (= gallery index order of the submission).

Only the pretrained backbone is used (no ReID checkpoint): facing is a generic visual property, and
this way the probe does not depend on, or wait for, a training run.
"""
import argparse
import csv
import os.path as osp
import random
from collections import Counter

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image

from data.datasets.bases import read_split_annotations, resolve_image_dir

SIGNAL = "trafficsignal"


def is_signal(cls):
    return (cls or "").lower() == SIGNAL


def load_split(root, split, require_ids=False):
    records, _ = read_split_annotations(root, split, require_ids=require_ids)
    img_dir = resolve_image_dir(root, split, records[0]["name"] if records else None)
    return [dict(r, path=osp.join(img_dir, r["name"])) for r in records]


def build_backbone(name, pretrain_path, device):
    import timm
    kwargs = dict(pretrained=True, num_classes=0, dynamic_img_size=True)
    if pretrain_path:
        f = pretrain_path
        if osp.isdir(f):
            f = next(osp.join(f, n) for n in ("model.safetensors", "pytorch_model.bin", "model.pth")
                     if osp.isfile(osp.join(f, n)))
        kwargs["pretrained_cfg_overlay"] = dict(file=f)
    return timm.create_model(name, **kwargs).eval().to(device)


class _Images(torch.utils.data.Dataset):
    def __init__(self, paths, tf):
        self.paths, self.tf = paths, tf

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.tf(Image.open(self.paths[i]).convert("RGB"))


@torch.no_grad()
def extract(model, paths, size, batch, device, workers):
    """[CLS | mean of patch tokens] of the last layer, each half L2-normalised -> (N, 2*D)."""
    tf = T.Compose([T.Resize((size, size), interpolation=T.InterpolationMode.BICUBIC), T.ToTensor(),
                    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    loader = torch.utils.data.DataLoader(_Images(paths, tf), batch_size=batch, num_workers=workers)
    n_prefix = getattr(model, "num_prefix_tokens", 1)
    out = []
    for x in loader:
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device.startswith("cuda")):
            tok = model.forward_features(x.to(device)).float()
        cls, mean = tok[:, 0], tok[:, n_prefix:].mean(1)
        out.append(torch.cat([torch.nn.functional.normalize(cls, dim=1),
                              torch.nn.functional.normalize(mean, dim=1)], 1).cpu())
        print("  features {}/{}".format(sum(len(o) for o in out), len(paths)), end="\r")
    print()
    return torch.cat(out).numpy()


def logreg():
    from sklearn.linear_model import LogisticRegression
    return LogisticRegression(C=1.0, max_iter=5000, class_weight="balanced")


def cross_val(X, y, folds=5, seed=0):
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    folds = min(folds, min(Counter(y).values()))
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    return cross_val_predict(logreg(), X, y, cv=cv)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="Kaggle dataset folder (train/query/test + *_classes.csv)")
    ap.add_argument("--labels", default="facing_labels.csv", help="output of label_facing.py")
    ap.add_argument("--urbam_root", default="", help="UrbAM-ReID folder: also label its query/test signals")
    ap.add_argument("--model", default="vit_large_patch16_dinov3.lvd1689m")
    ap.add_argument("--pretrain_path", default="", help="local model.safetensors (or its folder); '' = HF hub")
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--lo", type=float, default=0.2, help="p_back below this -> front")
    ap.add_argument("--hi", type=float, default=0.8, help="p_back above this -> back")
    ap.add_argument("--class_per", type=int, default=300, help="train images per class for the UrbAM class probe")
    ap.add_argument("--out", default="facing_pred.csv")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    # ---- labelled train signals
    train = {r["name"]: r for r in load_split(args.root, "train", require_ids=True)}
    with open(args.labels) as fh:
        lab = [r for r in csv.DictReader(fh)]
    lab_tr = [r for r in lab if r["split"] == "train" and r["imageName"] in train]
    if len(lab_tr) < len(lab):
        print("note: using the {} train-split labels of {} rows".format(len(lab_tr), len(lab)))
    fb = [r for r in lab_tr if r["facing"] in ("front", "back")]
    unclear = [r for r in lab_tr if r["facing"] == "unclear"]
    print("labels: {}".format(dict(Counter(r["facing"] for r in lab_tr))))

    # ---- everything to embed, de-duplicated by path
    targets = [("kaggle", s, r) for s in ("query", "test") for r in load_split(args.root, s)]
    cls_train = []
    if args.urbam_root:
        targets += [("urbam", s, r) for s in ("query", "test") for r in load_split(args.urbam_root, s, True)]
        by_cls = {}
        for r in train.values():
            by_cls.setdefault(r["cls"], []).append(r)
        for c, rs in sorted(by_cls.items()):
            cls_train += rng.sample(rs, min(args.class_per, len(rs)))
    need = [train[r["imageName"]]["path"] for r in fb + unclear] + [r["path"] for r in cls_train]
    need += [r["path"] for d, s, r in targets if d == "urbam" or is_signal(r["cls"])]
    paths = list(dict.fromkeys(need))
    print("embedding {} images with {} at {}px on {}".format(len(paths), args.model, args.size, args.device))
    model = build_backbone(args.model, args.pretrain_path, args.device)
    feats = extract(model, paths, args.size, args.batch, args.device, args.workers)
    F = {p: f for p, f in zip(paths, feats)}

    # ---- facing probe: cross-validation, then fit on all labels
    X = np.stack([F[train[r["imageName"]]["path"]] for r in fb])
    y = np.array([r["facing"] for r in fb], dtype=object)
    pred = cross_val(X, y, seed=args.seed).astype(str).astype(object)
    print("\nfacing probe, {}-image cross-validation: accuracy {:.3f}".format(len(y), (pred == y).mean()))
    for t in ("front", "back"):
        print("  true {:5s} -> predicted {}".format(t, dict(Counter(pred[y == t]))))
    for r, p in zip(fb, pred):
        if p != r["facing"]:
            print("  wrong: train/{}  labelled {}, predicted {}".format(r["imageName"], r["facing"], p))
    probe = logreg().fit(X, y)
    back_col = list(probe.classes_).index("back")
    if unclear:
        pu = probe.predict_proba(np.stack([F[train[r["imageName"]]["path"]] for r in unclear]))[:, back_col]
        print("  your 'unclear' images: p_back {}".format(" ".join("{:.2f}".format(p) for p in sorted(pu))))

    # ---- class probe for UrbAM (no class labels there)
    cls_probe = None
    if cls_train:
        Xc = np.stack([F[r["path"]] for r in cls_train])
        yc = np.array([r["cls"] for r in cls_train])
        pc = cross_val(Xc, yc, seed=args.seed)
        sig_true, sig_pred = np.vectorize(is_signal)(yc), np.vectorize(is_signal)(pc)
        print("\nclass probe, {}-image cross-validation: accuracy {:.3f} (signal vs rest {:.3f})".format(
            len(yc), (pc == yc).mean(), (sig_true == sig_pred).mean()))
        cls_probe = logreg().fit(Xc, yc)

    # ---- predict and write
    rows = []
    for d, s, r in targets:
        f = F.get(r["path"])
        if d == "urbam":
            pr = cls_probe.predict_proba(f[None])[0]
            cls = cls_probe.classes_[pr.argmax()]
            p_sig = float(pr[[is_signal(c) for c in cls_probe.classes_]].sum())
        else:
            cls, p_sig = r["cls"], 1.0 if is_signal(r["cls"]) else 0.0
        if is_signal(cls):
            pb = float(probe.predict_proba(f[None])[0, back_col])
            facing = "front" if pb < args.lo else "back" if pb > args.hi else "unclear"
            rows.append([d, s, r["name"], cls, "{:.3f}".format(p_sig), "{:.3f}".format(pb), facing])
        else:
            rows.append([d, s, r["name"], cls, "{:.3f}".format(p_sig), "", "na"])
    with open(args.out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["dataset", "split", "imageName", "cls", "p_signal", "p_back", "facing"])
        w.writerows(rows)

    print("\npredicted facing of signals (gallery = c001-c003, query = opposite direction c004):")
    for d in dict.fromkeys(r[0] for r in rows):
        for s in ("query", "test"):
            c = Counter(r[6] for r in rows if r[0] == d and r[1] == s and r[6] != "na")
            n = sum(c.values())
            if n:
                print("  {:6s} {:5s} {:4d} signals: {}  (back {:.0%})".format(
                    d, s, n, dict(c), c["back"] / n))
    print("Expect roughly: back share of the queries ~ front share of the gallery (each sign flips side).")
    print("wrote {} rows to {}".format(len(rows), args.out))


if __name__ == "__main__":
    main()
