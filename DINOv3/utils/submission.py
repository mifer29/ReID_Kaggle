import csv
import os

import numpy as np


def track_prefix(track_path):
    """'results/track.txt' -> 'results/track' (same naming as the PAT update.py)."""
    return track_path[:-4] if track_path.endswith(".txt") else track_path


def write_submission(dist, query_names, track_path, topk=100):
    """Write the PAT-style track file and the Kaggle CSV.

    <track_path>                      one line per query: top-k gallery indices (1-based)
    <prefix>_submission.csv           imageName,Corresponding Indexes   <- upload this to Kaggle
    Gallery index i (1-based) = i-th row of test.csv, exactly as in the baseline.
    """
    assert dist.shape[0] == len(query_names)
    out_dir = os.path.dirname(track_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    k = min(topk, dist.shape[1])
    indices = np.argsort(dist, axis=1, kind="stable")[:, :k]

    with open(track_path, "w") as f:
        for row in indices:
            f.write(" ".join(map(str, (row + 1).tolist())) + "\n")

    csv_path = track_prefix(track_path) + "_submission.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["imageName", "Corresponding Indexes"])
        for name, row in zip(query_names, indices):
            writer.writerow([name, " ".join(map(str, (row + 1).tolist()))])
    return csv_path


def read_submission_names(csv_path):
    with open(csv_path, newline="") as f:
        reader = csv.reader(f)
        next(reader)
        return [row[0] for row in reader]
