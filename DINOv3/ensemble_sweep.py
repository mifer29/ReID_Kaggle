"""Per-class ensemble weights on a LABELLED set (UrbAM query -> test), from saved final distances.

Each input is the --save_dist output of cluster_sweep.py for one model (its full pipeline: class filter,
facing penalty, re-ranking, clustering). The class filter makes every query class an independent problem, so
the weights can be chosen per class: for each class, every weight combination of the grid is scored on that
class's queries.

    python ensemble_sweep.py --runs dev.npz xdir.npz cs.npz --names dev xdir cs

Prints: each model alone (overall + per class), the plain average, the best weights per class, and the overall
mAP when every class uses its own best weights (optimistic: chosen on the same queries; bins have only ~20).
Then use the weights on Kaggle with ensemble.py --class_weights.
"""
import argparse
import itertools

import numpy as np

from data.class_sizes import canonical_class
from utils.metrics import eval_func, format_per_class, per_class_map


def floats(s):
    return [float(v) for v in s.split(",")]


def mix(dists, w):
    w = np.asarray(w, dtype=np.float64)
    return sum(wi * d for wi, d in zip(w, dists) if wi) / w.sum()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True, help=".npz files from cluster_sweep.py --save_dist")
    ap.add_argument("--names", nargs="+", default=None, help="short name per run")
    ap.add_argument("--grid", type=floats, default=floats("0,0.5,1,2"), help="weights tried per model")
    ap.add_argument("--top", type=int, default=5, help="rows shown per class")
    args = ap.parse_args()
    names = args.names or ["m{}".format(i) for i in range(len(args.runs))]
    assert len(names) == len(args.runs), "one name per run"

    zs = [np.load(r, allow_pickle=False) for r in args.runs]
    ref = zs[0]
    for r, z in zip(args.runs, zs):
        for k in ("q_names", "g_names", "q_ids", "g_ids"):
            if not np.array_equal(z[k], ref[k]):
                raise SystemExit("{}: {} differ from {} (different dataset?)".format(r, k, args.runs[0]))
        print("{:8s} {}".format(names[args.runs.index(r)], str(z["setting"])))
    dists = [z["dist"].astype(np.float64) for z in zs]
    q_ids, g_ids, q_cams, g_cams = ref["q_ids"], ref["g_ids"], ref["q_cams"], ref["g_cams"]
    q_cls = [str(canonical_class(c)) for c in ref["q_cls"]]
    classes = sorted(set(q_cls))
    rows = {c: np.asarray([x == c for x in q_cls]) for c in classes}

    def score(d):
        cmc, m = eval_func(d, q_ids, g_ids, q_cams, g_cams)
        return m, per_class_map(d, q_ids, g_ids, q_cams, g_cams, q_cls)

    print("\nsingle models and plain average:")
    for n, d in list(zip(names, dists)) + [("average", mix(dists, [1] * len(dists)))]:
        m, pc = score(d)
        print("  {:8s} mAP {:.2%} | {}".format(n, m, format_per_class(pc)))

    combos = [w for w in itertools.product(args.grid, repeat=len(dists)) if sum(w) > 0]
    # drop multiples (0.5,0.5,0.5 = 1,1,1): keep the first of each normalised weight vector
    seen, uniq = set(), []
    for w in combos:
        key = tuple(np.round(np.asarray(w) / sum(w), 4))
        if key not in seen:
            seen.add(key)
            uniq.append(w)
    print("\n{} weight combinations per class ({} = {})".format(len(uniq), "/".join(names), "weights"))
    per_class = {c: [] for c in classes}
    for w in uniq:
        pc = per_class_map(mix(dists, w), q_ids, g_ids, q_cams, g_cams, q_cls)
        for c in classes:
            per_class[c].append((pc[c][1], w))

    best_w = {}
    for c in classes:
        res = sorted(per_class[c], key=lambda r: -r[0] if r[0] == r[0] else 1)
        best_w[c] = res[0][1]
        singles = {names[i]: next(m for m, w in per_class[c] if sum(1 for x in w if x) == 1 and w[i])
                   for i in range(len(names))}
        print("\n{} ({} queries): alone {}".format(c, int(rows[c].sum()),
                                                  "  ".join("{} {:.1%}".format(n, m) for n, m in singles.items())))
        for m, w in res[:args.top]:
            print("    {:>16s}  {:.1%}".format("/".join("{:g}".format(x) for x in w), m))

    routed = np.zeros_like(dists[0])
    for c in classes:
        routed[rows[c]] = mix(dists, best_w[c])[rows[c]]
    m, pc = score(routed)
    print("\nbest weights per class -> overall mAP {:.2%} (optimistic) | {}".format(m, format_per_class(pc)))
    print("ensemble.py --class_weights " + " ".join(
        "{}:{}".format(c, ",".join("{:g}".format(x) for x in best_w[c])) for c in classes))


if __name__ == "__main__":
    main()
