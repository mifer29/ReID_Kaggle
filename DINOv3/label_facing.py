"""Keyboard labelling of traffic-signal facing (front / back) for the facing filter.

    python label_facing.py --root /Users/miguel/Desktop/kaggleimagen/Urban2026

Keys:  f = front (painted face)   b = back (plain metal)   u = unclear (side view, double-sided, mixed)
       z = undo last label        q = save and quit

Labels are appended to --out after every key press, so you can quit any time and re-run to continue:
already-labelled images are skipped. Output columns: split,imageName,facing.
Default sample: 200 train-split signals (c001-c003, one image per identity). The train split shows both
faces (signals on both sides of the road). query/test images are test data: hand-labelling them is
usually against Kaggle rules, so add them with --splits only if the rules allow it.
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
KEYS = {"f": "front", "b": "back", "u": "unclear"}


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/Users/miguel/Desktop/kaggleimagen/Urban2026")
    ap.add_argument("--splits", default="train",
                    help="comma list of train,query,test (query/test are test data: check the rules first)")
    ap.add_argument("--per_split", type=int, default=200)
    ap.add_argument("--out", default="facing_labels.csv")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    todo = [x for s in args.splits.split(",") for x in signal_images(args.root, s.strip(), args.per_split, rng)]
    rng.shuffle(todo)  # interleave splits

    labels = []  # [(split, name, facing)] in order, including those from earlier sessions
    if osp.exists(args.out):
        with open(args.out) as fh:
            labels = [(r["split"], r["imageName"], r["facing"]) for r in csv.DictReader(fh)]
    done = {(s, n) for s, n, _ in labels}
    todo = [x for x in todo if (x[0], x[1]) not in done]
    if not todo:
        print("Nothing left to label in this sample ({} labels in {}).".format(len(labels), args.out))
        return

    def save():
        tmp = args.out + ".tmp"
        with open(tmp, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["split", "imageName", "facing"])
            w.writerows(labels)
        os.replace(tmp, args.out)

    for k in [k for k in matplotlib.rcParams if k.startswith("keymap.")]:
        matplotlib.rcParams[k] = []  # free f/b/u/z/q from matplotlib's own shortcuts
    fig, ax = plt.subplots(figsize=(6, 7))
    state = {"i": 0, "n_new": 0}

    def show():
        ax.clear()
        ax.axis("off")
        if state["i"] >= len(todo):
            ax.set_title("Done: {} labels saved to {}".format(len(labels), args.out))
            fig.canvas.draw_idle()
            return
        split, name, path = todo[state["i"]]
        ax.imshow(Image.open(path).convert("RGB"))
        ax.set_title("{}/{}   {} {}\nf = front   b = back   u = unclear   z = undo   q = quit".format(
            state["i"] + 1, len(todo), split, name), fontsize=10)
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
        elif key in KEYS and state["i"] < len(todo):
            split, name, _ = todo[state["i"]]
            labels.append((split, name, KEYS[key]))
            state["n_new"] += 1
            state["i"] += 1
            save()
            show()

    fig.canvas.mpl_connect("key_press_event", on_key)
    show()
    plt.show()
    save()
    counts = {v: sum(1 for *_, f in labels if f == v) for v in KEYS.values()}
    print("{} labels in {}: {}".format(len(labels), args.out, counts))


if __name__ == "__main__":
    main()
