"""Keyboard labelling of traffic-signal attributes: facing (front / back) or shape.

Facing, 200 train-split signals (input of facing_probe.py):
    python label_facing.py
Facing, only the Kaggle query/test signals the probe is unsure about (p_back in [--lo, --hi]), most uncertain
first; apply them with apply_facing_labels.py (allowed: per-image attributes on test data, teacher 2026-12-09):
    python label_facing.py --from_pred facing_pred.csv
Shape, 300 train-split signals (one image per identity):
    python label_facing.py --attr shape --per_split 300

Facing keys:  f = front (painted face)   b = back (plain metal)   u = unclear (side view, double-sided, mixed)
Shape keys:   c = circle   t = triangle (point up)   v = inverted triangle (yield)   o = octagon (stop)
              s = square   r = rectangle   d = diamond   m = several plates of different shapes   u = unclear
Always:       z = undo last label   q = save and quit

Labels are written to --out (default <attr>_labels.csv) after every key press, so you can quit any time and
re-run to continue: already-labelled images are skipped. Output columns: split,imageName,<attr>.
"""
import argparse
import csv
import os
import os.path as osp
import random

import matplotlib
import matplotlib.pyplot as plt
from PIL import Image

SPLITS = {"train": ("train_classes.csv", "image_train"),
          "query": ("query_classes.csv", "image_query"),
          "test": ("test_classes.csv", "image_test")}
ATTR_KEYS = {
    "facing": {"f": "front", "b": "back", "u": "unclear"},
    "shape": {"c": "circle", "t": "triangle", "v": "inverted_triangle", "o": "octagon", "s": "square",
              "r": "rectangle", "d": "diamond", "m": "multiple", "u": "unclear"},
}


def signal_images(root, split, per_split, rng):
    csv_name, img_dir = SPLITS[split]
    with open(osp.join(root, csv_name)) as fh:
        rows = [r for r in csv.DictReader(fh) if r["Class"].lower() == "trafficsignal"]
    if "Corresponding Indexes" in rows[0]:  # labelled split: one random image per identity, for variety
        by_id = {}
        for r in rows:
            by_id.setdefault(r["Corresponding Indexes"], []).append(r)
        rows = [rng.choice(v) for v in by_id.values()]
    rng.shuffle(rows)
    return [(split, r["imageName"], osp.join(root, img_dir, r["imageName"])) for r in rows[:per_split]]


def uncertain_images(root, pred_path, lo, hi):
    """Kaggle query/test signals with probe p_back in [lo, hi], most uncertain (closest to 0.5) first."""
    with open(pred_path) as fh:
        rows = [r for r in csv.DictReader(fh)
                if r["dataset"] == "kaggle" and r["split"] in ("query", "test") and r["p_back"]
                and lo <= float(r["p_back"]) <= hi]
    rows.sort(key=lambda r: abs(float(r["p_back"]) - 0.5))
    return [(r["split"], r["imageName"], osp.join(root, SPLITS[r["split"]][1], r["imageName"]),
             "probe p_back {:.2f}".format(float(r["p_back"]))) for r in rows]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/Users/miguel/Desktop/kaggleimagen/Urban2026")
    ap.add_argument("--attr", default="facing", choices=sorted(ATTR_KEYS))
    ap.add_argument("--splits", default="train", help="comma list of train,query,test")
    ap.add_argument("--per_split", type=int, default=200)
    ap.add_argument("--from_pred", default="",
                    help="facing_pred.csv: label only the Kaggle query/test signals with p_back in [--lo, --hi]")
    ap.add_argument("--lo", type=float, default=0.1)
    ap.add_argument("--hi", type=float, default=0.9)
    ap.add_argument("--out", default="", help="default: <attr>_labels.csv")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    keys = ATTR_KEYS[args.attr]
    args.out = args.out or "{}_labels.csv".format(args.attr)

    rng = random.Random(args.seed)
    if args.from_pred:
        todo = uncertain_images(args.root, args.from_pred, args.lo, args.hi)
        print("{} Kaggle query/test signals with probe p_back in [{}, {}]".format(len(todo), args.lo, args.hi))
    else:
        todo = [x + ("",) for s in args.splits.split(",")
                for x in signal_images(args.root, s.strip(), args.per_split, rng)]
        rng.shuffle(todo)  # interleave splits

    labels = []  # [(split, name, label)] in order, including those from earlier sessions
    if osp.exists(args.out):
        with open(args.out) as fh:
            labels = [(r["split"], r["imageName"], r[args.attr]) for r in csv.DictReader(fh)]
    done = {(s, n) for s, n, _ in labels}
    todo = [x for x in todo if (x[0], x[1]) not in done]
    if not todo:
        print("Nothing left to label in this sample ({} labels in {}).".format(len(labels), args.out))
        return

    def save():
        tmp = args.out + ".tmp"
        with open(tmp, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["split", "imageName", args.attr])
            w.writerows(labels)
        os.replace(tmp, args.out)

    for k in [k for k in matplotlib.rcParams if k.startswith("keymap.")]:
        matplotlib.rcParams[k] = []  # free the label keys from matplotlib's own shortcuts
    fig, ax = plt.subplots(figsize=(7, 7.5))
    state = {"i": 0, "n_new": 0}

    def show():
        ax.clear()
        ax.axis("off")
        if state["i"] >= len(todo):
            ax.set_title("Done: {} labels saved to {}".format(len(labels), args.out))
            fig.canvas.draw_idle()
            return
        split, name, path, note = todo[state["i"]]
        ax.imshow(Image.open(path).convert("RGB"))
        legend = "   ".join("{} = {}".format(k, v) for k, v in keys.items())
        ax.set_title("{}/{}   {} {}   {}\n{}\nz = undo   q = quit".format(
            state["i"] + 1, len(todo), split, name, note, legend), fontsize=9)
        fig.canvas.draw_idle()

    def on_key(event):
        key = (event.key or "").lower()
        if key == "q":
            save()
            plt.close(fig)
        elif key == "z" and state["n_new"] > 0:
            labels.pop()
            state["n_new"] -= 1
            state["i"] -= 1
            save()
            show()
        elif key in keys and state["i"] < len(todo):
            split, name = todo[state["i"]][:2]
            labels.append((split, name, keys[key]))
            state["n_new"] += 1
            state["i"] += 1
            save()
            show()

    fig.canvas.mpl_connect("key_press_event", on_key)
    show()
    plt.show()
    save()
    counts = {v: sum(1 for *_, f in labels if f == v) for v in keys.values()}
    print("{} labels in {}: {}".format(len(labels), args.out, counts))


if __name__ == "__main__":
    main()
