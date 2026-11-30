"""Ensemble several update.py runs by averaging their final (re-ranked) distance matrices.

    python ensemble.py --runs results/dinov3_A/track results/dinov3_B/track --track results/ensemble/track

--runs are the --track paths given to update.py (their <track>_dist.npy and
<track>_submission.csv are read). Use the same post-processing in every run so the
distance scales are comparable.
"""
import argparse

import numpy as np

from utils.submission import read_submission_names, track_prefix, write_submission

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Average the distance matrices of several runs")
    parser.add_argument("--runs", nargs="+", required=True, help="--track paths used with update.py")
    parser.add_argument("--weights", nargs="+", type=float, default=None, help="one weight per run (default 1)")
    parser.add_argument("--track", required=True, help="output track path")
    parser.add_argument("--topk", type=int, default=100)
    args = parser.parse_args()

    weights = args.weights or [1.0] * len(args.runs)
    assert len(weights) == len(args.runs), "one weight per run"
    names, dist = None, None
    for run, w in zip(args.runs, weights):
        prefix = track_prefix(run)
        d = np.load(prefix + "_dist.npy")
        n = read_submission_names(prefix + "_submission.csv")
        if names is None:
            names, dist = n, w * d
        else:
            if n != names or d.shape != dist.shape:
                raise ValueError("{} does not match the first run (different query/gallery)".format(run))
            dist = dist + w * d
        print("added {} (weight {}, shape {})".format(prefix + "_dist.npy", w, d.shape))
    dist = dist / sum(weights)
    csv_path = write_submission(dist, names, args.track, topk=args.topk)
    np.save(track_prefix(args.track) + "_dist.npy", dist.astype(np.float32))
    print("Kaggle submission: {}".format(csv_path))
