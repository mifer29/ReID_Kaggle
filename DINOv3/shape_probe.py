"""Shape probe for traffic signals (input for the shape penalty at retrieval, TEST.SHAPE_FILE).

The outline of a sign (circle, triangle, square, ...) is visible from the front AND from the back, so unlike the
painted face it survives the change of driving direction between query and gallery. This fits a logistic
regression on frozen pretrained DINOv3 features of the hand-labelled TRAIN signals (shape_labels.csv from
label_facing.py --attr shape) and predicts shape probabilities for every signal listed in facing_pred.csv
(Kaggle query/test and, if present, UrbAM query/test).

    python shape_probe.py --root /media/DiscoLocal/MUDLAVSP/Miguel/Imagen/Urban2026 \
        --urbam_root /media/DiscoLocal/MUDLAVSP/Miguel/Imagen/UrbAM-ReID

Output (--out, default shape_pred.csv), one row per signal image:
    dataset,split,imageName,shape,conf,p_<shape1>,p_<shape2>,...
"""
import argparse
import csv
from collections import Counter

import numpy as np
import torch

from facing_probe import build_backbone, cross_val, extract, load_split, logreg


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="Kaggle dataset folder")
    ap.add_argument("--urbam_root", default="", help="UrbAM-ReID folder (for its rows in facing_pred.csv)")
    ap.add_argument("--labels", default="shape_labels.csv", help="output of label_facing.py --attr shape")
    ap.add_argument("--facing", default="facing_pred.csv", help="facing_probe.py output: lists the signal images")
    ap.add_argument("--drop", default="unclear", help="comma list of labels left out of training")
    ap.add_argument("--merge", default="", help="e.g. 'square+rectangle': treat these labels as one shape")
    ap.add_argument("--model", default="vit_large_patch16_dinov3.lvd1689m")
    ap.add_argument("--pretrain_path", default="", help="local model.safetensors (or its folder); '' = HF hub")
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="shape_pred.csv")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    merge = {}
    for spec in [s for s in args.merge.split(",") if s]:
        parts = spec.split("+")
        for p in parts:
            merge[p] = "+".join(parts)
    drop = set(s for s in args.drop.split(",") if s)

    # ---- labelled train signals
    train = {r["name"]: r for r in load_split(args.root, "train", require_ids=True)}
    with open(args.labels) as fh:
        lab = [r for r in csv.DictReader(fh) if r["split"] == "train" and r["imageName"] in train]
    lab = [dict(r, shape=merge.get(r["shape"], r["shape"])) for r in lab if r["shape"] not in drop]
    counts = Counter(r["shape"] for r in lab)
    print("labels used: {}".format(dict(counts.most_common())))
    rare = [c for c, n in counts.items() if n < 5]
    if rare:
        print("note: dropping shapes with fewer than 5 labels: {}".format(rare))
        lab = [r for r in lab if r["shape"] not in rare]

    # ---- signal images to predict (from the facing file)
    with open(args.facing) as fh:
        sig = [r for r in csv.DictReader(fh) if r["p_back"] != ""]
    roots = {"kaggle": args.root, "urbam": args.urbam_root}
    path_of = {}
    for d, s in sorted({(r["dataset"], r["split"]) for r in sig}):
        if not roots.get(d):
            print("note: no folder given for '{}' -> its {} signals are skipped".format(
                d, sum(1 for r in sig if r["dataset"] == d)))
            continue
        for rec in load_split(roots[d], s, require_ids=(d == "urbam")):
            path_of[(d, s, rec["name"])] = rec["path"]
    targets = [r for r in sig if (r["dataset"], r["split"], r["imageName"]) in path_of]

    paths = list(dict.fromkeys([train[r["imageName"]]["path"] for r in lab] +
                               [path_of[(r["dataset"], r["split"], r["imageName"])] for r in targets]))
    print("embedding {} images with {} at {}px on {}".format(len(paths), args.model, args.size, args.device))
    model = build_backbone(args.model, args.pretrain_path, args.device)
    feats = extract(model, paths, args.size, args.batch, args.device, args.workers)
    F = {p: f for p, f in zip(paths, feats)}

    # ---- cross-validation, then fit on all labels
    X = np.stack([F[train[r["imageName"]]["path"]] for r in lab])
    y = np.array([r["shape"] for r in lab], dtype=object)
    pred = cross_val(X, y, seed=args.seed).astype(str).astype(object)
    print("\nshape probe, {}-image cross-validation: accuracy {:.3f}".format(len(y), (pred == y).mean()))
    classes = sorted(set(y))
    print("  confusion (rows = your label, columns = predicted):")
    print("  {:>18s} ".format("") + " ".join("{:>8.8s}".format(c) for c in classes))
    for t in classes:
        print("  {:>18s} ".format(t) + " ".join("{:8d}".format(int(((y == t) & (pred == p)).sum()))
                                                 for p in classes))
    probe = logreg().fit(X, y)
    cls = list(probe.classes_)

    rows = []
    for r in targets:
        p = probe.predict_proba(F[path_of[(r["dataset"], r["split"], r["imageName"])]][None])[0]
        rows.append([r["dataset"], r["split"], r["imageName"], cls[int(p.argmax())], "{:.3f}".format(p.max())]
                    + ["{:.4f}".format(v) for v in p])
    with open(args.out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["dataset", "split", "imageName", "shape", "conf"] + ["p_" + c for c in cls])
        w.writerows(rows)

    print("\npredicted shapes of signals:")
    for d in dict.fromkeys(r[0] for r in rows):
        for s in ("query", "test"):
            sub = [r for r in rows if r[0] == d and r[1] == s]
            if sub:
                c = Counter(r[3] for r in sub)
                print("  {:6s} {:5s} {:4d}: {}  (conf < 0.6: {})".format(
                    d, s, len(sub), dict(c.most_common()), sum(float(r[4]) < 0.6 for r in sub)))
    print("wrote {} rows to {}".format(len(rows), args.out))


if __name__ == "__main__":
    main()
