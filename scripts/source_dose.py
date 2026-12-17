"""Two checks prompted by 'lifetime of the electron source':
1. Source dimming: thin the counts of each kit dev series by g_k = 1 - r*k per frame (binomial thinning keeps the
   noise exactly Poisson), recompute all features, and predict each case with the model trained on the other 29
   unchanged cases (leave-one-out). Counts how many predictions flip and the kit score. The kit's instrument class
   does not include a source change, so this is a robustness test, not a scored class.
2. Dose as a feature: add the case's dose rate and accumulated dose (rate x 8 s) from cases.csv and rerun
   leave-one-out.

    python -m scripts.source_dose        -> results/source_dose.json
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np

from scripts.evaluate import apply_prior, make_model, matrix
from tem_origin.features import GROUPS, ORIGINS, case_features, load_cases, load_series, score


def loo(X, y, spec, Xtest=None):
    P = np.zeros((len(y), 3))
    for i in range(len(y)):
        tr = np.arange(len(y)) != i
        m = make_model("lr").fit(X[tr], y[tr])
        xi = (X if Xtest is None else Xtest)[i:i + 1]
        P[i, m.classes_] = m.predict_proba(xi)[0]
    return apply_prior(P, spec)


def main():
    data = Path("data/kit")
    cases = load_cases(data)
    feats, _ = pickle.loads((data / "features_n5.pkl").read_bytes())
    dev = [i for i, c in enumerate(cases) if c["origin"]]
    fdev = [feats[i] for i in dev]
    y = np.array([ORIGINS.index(cases[i]["origin"]) for i in dev])
    spec = [cases[i]["specimen"] for i in dev]
    truth = [cases[i]["origin"] for i in dev]
    res = {}
    for variant, groups in (("all groups", list(GROUPS)), ("without intensity group", [g for g in GROUPS if g != "intensity"])):
        res[variant] = run(data, cases, dev, fdev, y, spec, truth, groups)

    print(json.dumps(res, indent=1))
    Path("results/source_dose.json").write_text(json.dumps(res, indent=1))


def run(data, cases, dev, fdev, y, spec, truth, groups):
    X, cols = matrix(fdev, groups)
    P0 = loo(X, y, spec); pred0 = [ORIGINS[k] for k in P0.argmax(1)]
    res = dict(reference=score(truth, pred0, spec))
    rng = np.random.default_rng(0)
    for r in (0.0, 0.02, 0.05):
        fd = []
        for i in dev:
            F, s = load_series(data, cases[i])
            g = 1 - r * np.arange(len(F))
            Fd = np.stack([rng.binomial(f.astype(np.int64), gk) for f, gk in zip(F, g)]).astype(np.float64)
            fd.append(case_features(Fd, s, float(cases[i]["pixel_A"]), groups))
        Xd, _ = matrix(fd, groups)
        P = loo(X, y, spec, Xtest=Xd); pred = [ORIGINS[k] for k in P.argmax(1)]
        flips = [dict(case=cases[i]["case"], truth=t, before=a, after=b)
                 for i, t, a, b in zip(dev, truth, pred0, pred) if a != b]
        res[f"dim_{int(r * 100)}pct_per_frame"] = dict(score=score(truth, pred, spec), n_flips=len(flips), flips=flips)
        print(groups[:1], r, res[f"dim_{int(r * 100)}pct_per_frame"]["score"], res[f"dim_{int(r * 100)}pct_per_frame"]["n_flips"])

    rate = np.array([float(cases[i]["dose_e_per_A2_per_s"]) for i in dev])
    extra = np.c_[np.log1p(rate), np.log1p(rate * 8.0)]
    P = loo(np.c_[X, extra], y, spec)
    res["with_dose_features"] = score(truth, [ORIGINS[k] for k in P.argmax(1)], spec)
    return res


if __name__ == "__main__":
    main()
