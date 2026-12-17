"""Challenge 1.10: how much to trust the dev score (30 labelled cases).

    python -m scripts.stats --data data/tem_origin --out results/origin

- permutation test: shuffle the dev labels, rerun the same leave-one-out pipeline; p = share of shuffles that
  score at least as well as the real labels;
- repeated stratified 5-fold CV (20 repeats): spread of the score under other splits;
- bootstrap over dev cases of the leave-one-out predictions: 90 % interval;
- frames needed: leave-one-out score using only the first n frames (needs features_n{n}.pkl, made by
  scripts/evaluate.py --frames n).
Reads the feature cache written by scripts/evaluate.py.
"""
from __future__ import annotations

import argparse
import json
import pickle
import warnings
from pathlib import Path

import numpy as np

from tem_origin.features import DEFAULT_GROUPS, GROUPS, ORIGINS, load_cases, score
from scripts.evaluate import apply_prior, evaluate, make_model, matrix

warnings.filterwarnings("ignore")


def load(data, n=5):
    feats, _ = pickle.loads((Path(data) / f"features_n{n}.pkl").read_bytes())
    for g in GROUPS:
        keys = sorted({k for f in feats for k in f.get(g, {}) if not k.startswith("_")})
        for f in feats:
            f[g] = {k: f.get(g, {}).get(k, np.nan) for k in keys}
    return feats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/kit")
    ap.add_argument("--out", default="results")
    ap.add_argument("--perms", type=int, default=200)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    cases = load_cases(a.data)
    dev = [i for i, c in enumerate(cases) if c["origin"]]
    y = np.array([ORIGINS.index(cases[i]["origin"]) for i in dev])
    spec = [cases[i]["specimen"] for i in dev]
    feats = load(a.data)
    X, _ = matrix([feats[i] for i in dev], DEFAULT_GROUPS)
    res = {}
    real, P = evaluate(X, y, spec, "lr")
    res["loo_real"] = real
    # bootstrap of the LOO predictions
    pred = np.array([ORIGINS[k] for k in P.argmax(1)]); truth = np.array([ORIGINS[k] for k in y])
    bs = []
    for _ in range(2000):
        idx = rng.integers(0, len(y), len(y))
        bs.append(score(list(truth[idx]), list(pred[idx]), [spec[i] for i in idx])["final"])
    res["bootstrap_final_5_50_95"] = [float(np.percentile(bs, q)) for q in (5, 50, 95)]
    # permutation test (prior kept: it is legitimate knowledge, and it alone gives a nonzero score)
    perm = []
    for _ in range(a.perms):
        yp = rng.permutation(y)
        perm.append(evaluate(X, yp, spec, "lr")[0]["final"])
    perm = np.array(perm)
    res["perm_mean_95"] = [float(perm.mean()), float(np.percentile(perm, 95))]
    res["perm_p"] = float((1 + (perm >= real["final"]).sum()) / (1 + len(perm)))
    # repeated stratified 5-fold
    from sklearn.model_selection import StratifiedKFold
    rep = []
    for r in range(20):
        Pk = np.zeros((len(y), 3))
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=r).split(X, y):
            m = make_model("lr").fit(X[tr], y[tr])
            Pk[te[:, None], m.classes_[None]] = m.predict_proba(X[te])
        Pk = apply_prior(Pk, spec)
        rep.append(score(list(truth), [ORIGINS[k] for k in Pk.argmax(1)], spec)["final"])
    res["cv5x20_mean_sd_min_max"] = [float(np.mean(rep)), float(np.std(rep)), float(min(rep)), float(max(rep))]
    # frames needed
    fr = {}
    for n in (2, 3, 4, 5):
        p = Path(a.data) / f"features_n{n}.pkl"
        if p.exists():
            fn = load(a.data, n)
            Xn, _ = matrix([fn[i] for i in dev], DEFAULT_GROUPS)
            fr[n] = evaluate(Xn, y, spec, "lr")[0]
    res["frames_needed_loo"] = fr
    Path(a.out, "stats.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
