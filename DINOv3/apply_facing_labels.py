"""Override the probe's facing predictions with hand labels of Kaggle query/test signals.

    python apply_facing_labels.py --pred facing_pred.csv --labels facing_labels.csv --out facing_pred_hand.csv

Hand label front -> p_back 0, back -> p_back 1; 'unclear' keeps the probe's value. Only Kaggle query/test rows
are touched (train labels are the probe's training data, UrbAM stays probe-only so the sweeps keep measuring
the probe). Use the output as TEST.FACING_FILE for update.py.
"""
import argparse
import csv
from collections import Counter


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", default="facing_pred.csv")
    ap.add_argument("--labels", default="facing_labels.csv")
    ap.add_argument("--out", default="facing_pred_hand.csv")
    args = ap.parse_args()

    with open(args.labels) as fh:
        hand = {(r["split"], r["imageName"]): r["facing"] for r in csv.DictReader(fh)
                if r["split"] in ("query", "test")}
    with open(args.pred) as fh:
        reader = csv.DictReader(fh)
        fields, rows = reader.fieldnames, list(reader)

    stats = Counter()
    for r in rows:
        lab = hand.get((r["split"], r["imageName"])) if r["dataset"] == "kaggle" else None
        if lab not in ("front", "back") or not r["p_back"]:
            if lab == "unclear":
                stats["unclear (kept probe)"] += 1
            continue
        old = float(r["p_back"])
        stats["{} {}".format(r["split"], lab)] += 1
        if (old >= 0.5) != (lab == "back"):
            stats["probe was wrong"] += 1
        r["p_back"], r["facing"] = ("1.000", "back") if lab == "back" else ("0.000", "front")

    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print("{} hand labels for Kaggle query/test; applied: {}".format(len(hand), dict(stats)))
    print("wrote {}".format(args.out))


if __name__ == "__main__":
    main()
