"""Ensemble several update.py runs by averaging their final (re-ranked) distance matrices.

    python ensemble.py --runs results/dinov3_A/track results/dinov3_B/track --track results/ensemble/track

--runs are the --track paths given to update.py (their <track>_dist.npy and
<track>_submission.csv are read). Use the same post-processing in every run so the
distance scales are comparable.

Per-class weights (chosen on UrbAM with ensemble_sweep.py), one entry per query class, 'default' for the rest;
the query classes are read from <root>/query_classes.csv:

    python ensemble.py --runs A/track B/track C/track --track results/ens/track \
        --root /path/to/Urban2026 --class_weights crosswalk:1,1,2 default:1,1,0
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
    parser.add_argument("--class_weights", nargs="+", default=None,
                        help="per query class 'class:w1,w2,...' (one weight per run), plus 'default:...'")
    parser.add_argument("--root", default="", help="Kaggle dataset folder (query_classes.csv), for --class_weights")
    args = parser.parse_args()

    names, dists = None, []
    for run in args.runs:
        prefix = track_prefix(run)
        d = np.load(prefix + "_dist.npy")
        n = read_submission_names(prefix + "_submission.csv")
        if names is None:
            names = n
        elif n != names or d.shape != dists[0].shape:
            raise ValueError("{} does not match the first run (different query/gallery)".format(run))
        dists.append(d.astype(np.float64))
        print("loaded {} (shape {})".format(prefix + "_dist.npy", d.shape))

    def mix(w):
        assert len(w) == len(dists), "one weight per run"
        return sum(wi * d for wi, d in zip(w, dists) if wi) / float(sum(w))

    if args.class_weights:
        from data.class_sizes import canonical_class
        from data.datasets.bases import read_split_annotations
        if not args.root:
            raise SystemExit("--class_weights needs --root (folder with query_classes.csv)")
        table = {}
        for spec in args.class_weights:
            c, w = spec.split(":")
            table[canonical_class(c)] = [float(x) for x in w.split(",")]
        if "default" not in table:
            table["default"] = args.weights or [1.0] * len(dists)
        recs, _ = read_split_annotations(args.root, "query", require_ids=False)
        cls_of = {r["name"]: canonical_class(r["cls"]) for r in recs}
        missing = [n for n in names if n not in cls_of]
        if missing:
            raise SystemExit("{} queries have no class in {} (e.g. {})".format(len(missing), args.root, missing[0]))
        q_cls = np.asarray([cls_of[n] for n in names], dtype=object)
        dist = np.zeros_like(dists[0])
        for c in sorted(set(q_cls)):
            w = table.get(c, table["default"])
            rows = q_cls == c
            dist[rows] = mix(w)[rows]
            print("  {:14s} {:4d} queries  weights {}".format(c, int(rows.sum()), w))
    else:
        dist = mix(args.weights or [1.0] * len(dists))
    csv_path = write_submission(dist, names, args.track, topk=args.topk)
    np.save(track_prefix(args.track) + "_dist.npy", dist.astype(np.float32))
    print("Kaggle submission: {}".format(csv_path))
