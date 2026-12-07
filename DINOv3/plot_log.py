"""Plot training curves from a train_log.txt (also writes the numbers to a CSV).

    python plot_log.py models/dinov3_A/train_log.txt

Output next to the log: curves.png, curves.pdf (for the paper) and curves.csv.
If a run was resumed, repeated epochs keep their latest values.
loss / acc are epoch averages; id loss, triplet loss and lr come from the last logged iteration line.
"""
import csv
import os
import re
import sys

ITER = re.compile(r"Epoch\[(\d+)\] Iter\[\d+/\d+\] loss [\d.]+ \(id ([\d.]+), tri ([\d.]+)\) acc [\d.]+ lr ([\d.e+-]+)")
DONE = re.compile(r"Epoch (\d+) done in .*?loss (\d+\.\d+) acc (\d+\.\d+)")
VAL = re.compile(r"Validation on (\S+): mAP ([\d.]+)%")


def parse(path):
    epochs, current = {}, None
    with open(path) as f:
        for line in f:
            m = ITER.search(line)
            if m:
                row = epochs.setdefault(int(m.group(1)), {})
                row.update(id_loss=float(m.group(2)), triplet_loss=float(m.group(3)), lr=float(m.group(4)))
                continue
            m = DONE.search(line)
            if m:
                current = int(m.group(1))
                epochs.setdefault(current, {}).update(loss=float(m.group(2)), accuracy=float(m.group(3)))
                continue
            m = VAL.search(line)
            if m and current is not None:
                epochs[current]["mAP " + m.group(1)] = float(m.group(2))
    return epochs


def main():
    if len(sys.argv) != 2:
        sys.exit("usage: python plot_log.py models/<run>/train_log.txt")
    path = sys.argv[1]
    epochs = parse(path)
    if not epochs:
        sys.exit("No epoch lines found in " + path)
    keys = ["loss", "id_loss", "triplet_loss", "accuracy", "lr"]
    keys += sorted({k for row in epochs.values() for k in row if k.startswith("mAP ")})
    out = os.path.join(os.path.dirname(path) or ".", "curves")
    with open(out + ".csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["epoch"] + keys)
        for e in sorted(epochs):
            w.writerow([e] + [epochs[e].get(k, "") for k in keys])
    print("saved " + out + ".csv")

    try:
        import matplotlib
    except ImportError:
        sys.exit("For the figure install matplotlib:  pip install matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    titles = {"loss": "Total loss", "id_loss": "ID loss", "triplet_loss": "Triplet loss",
              "accuracy": "Training accuracy", "lr": "Learning rate"}
    ncols = 3
    nrows = (len(keys) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(11, 3 * nrows), squeeze=False)
    for ax, key in zip(axes.flat, keys):
        xy = [(e, epochs[e][key]) for e in sorted(epochs) if key in epochs[e]]
        if xy:
            x, y = zip(*xy)
            ax.plot(x, y, color="#2a78d6", linewidth=2, marker="o" if len(x) < 15 else None, markersize=5)
        ax.set_title(titles.get(key, key.replace("mAP ", "mAP (%) - ")), fontsize=10)
        ax.set_xlabel("epoch")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(True, linewidth=0.5, alpha=0.3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    for ax in list(axes.flat)[len(keys):]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out + ".png", dpi=150)
    fig.savefig(out + ".pdf")
    print("saved {0}.png and {0}.pdf".format(out))


if __name__ == "__main__":
    main()
