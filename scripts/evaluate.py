"""Challenge 1.10 evaluation: features for all 90 series, leave-one-out CV on the 30 labelled dev cases,
ablation per technique, frames-needed curve, conformal 'not sure' sets, and test predictions.

    python -m scripts.evaluate --data data/tem_origin --out results/origin [--baseline-pred path.csv]

The kit's public baseline is scored on the same dev cases when --baseline-pred is given (its predictions file,
produced by the kit's own baseline.py; the kit code is not copied here).
"""
from __future__ import annotations

import argparse
import csv
import json
import pickle
import time
import warnings
from pathlib import Path

import numpy as np

from tem_origin.features import DEFAULT_GROUPS, GROUPS, ORIGINS, case_features, load_cases, load_series, score

warnings.filterwarnings("ignore")

NEVER_BEAM = ("au", "si", "sto")   # kit README: these never occur as 'beam'
ONLY_BEAM = ("mof",)               # kit README: UiO-66 only occurs as 'beam'


def tf(x):
    return np.sign(x) * np.log1p(np.abs(x))


def matrix(feats, groups):
    cols = [(g, k) for g in groups for k in sorted(feats[0][g]) if not k.startswith("_")]
    X = np.array([[f[g].get(k, np.nan) for g, k in cols] for f in feats], float)
    X = np.nan_to_num(tf(X), nan=0.0, posinf=0.0, neginf=0.0)
    return X, cols


def apply_prior(P, specimens):
    P = P.copy()
    b = ORIGINS.index("beam")
    for i, s in enumerate(specimens):
        if s in NEVER_BEAM:
            P[i, b] = 0
        if s in ONLY_BEAM:
            P[i] = 0; P[i, b] = 1
    return P / P.sum(1, keepdims=True)


def make_model(kind):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    if kind == "lr":
        return make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=5000))
    return RandomForestClassifier(n_estimators=400, min_samples_leaf=2, random_state=0)


def loo_proba(X, y, kind):
    n = len(y)
    P = np.zeros((n, 3))
    for i in range(n):
        tr = np.arange(n) != i
        m = make_model(kind).fit(X[tr], y[tr])
        p = np.zeros(3); p[m.classes_] = m.predict_proba(X[i:i + 1])[0]
        P[i] = p
    return P


def evaluate(X, y, spec, kind, prior=True):
    P = loo_proba(X, y, kind)
    if prior:
        P = apply_prior(P, spec)
    pred = [ORIGINS[k] for k in P.argmax(1)]
    return score([ORIGINS[k] for k in y], pred, spec), P


def conformal_sets(P, y, alpha=0.2):
    """Split-conformal (leave-one-out over the LOO probabilities): for case i, the threshold is the
    ceil((n)(1-alpha))-th smallest score 1 - p_true among the other cases. Returns sets and coverage."""
    n = len(y)
    s = 1 - P[np.arange(n), y]
    sets = []
    for i in range(n):
        o = np.delete(s, i)
        q = np.sort(o)[min(len(o) - 1, int(np.ceil(len(o) * (1 - alpha))) - 1)]
        st = [ORIGINS[k] for k in range(3) if 1 - P[i, k] <= q + 1e-12]
        sets.append(st or [ORIGINS[int(P[i].argmax())]])  # never empty: keep the top class
    cov = float(np.mean([ORIGINS[y[i]] in sets[i] for i in range(n)]))
    return sets, cov


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/kit")
    ap.add_argument("--out", default="results")
    ap.add_argument("--baseline-pred", default="data/kit/baseline_pred.csv")
    ap.add_argument("--groups", default=",".join(DEFAULT_GROUPS), help="feature groups (default: all except intensity)")
    ap.add_argument("--frames", type=int, default=None, help="use only the first n frames (2-5)")
    ap.add_argument("--recompute", action="store_true")
    ap.add_argument("--quick", action="store_true", help="skip the ablation (frames-needed runs)")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    groups = a.groups.split(",")
    cases = load_cases(a.data)
    t0 = time.perf_counter()
    cache = Path(a.data) / f"features_n{a.frames or 5}.pkl"
    # The cache always holds every feature group (also those the chosen model leaves out, e.g. intensity), because
    # scripts.experiments and scripts.source_dose read it with all groups.
    feats, timing = (pickle.loads(cache.read_bytes()) if cache.exists() and not a.recompute
                     else ([{} for _ in cases], {}))
    missing = [g for g in GROUPS if any(g not in f for f in feats)]
    if missing:
        for c, f in zip(cases, feats):
            F, s = load_series(a.data, c)
            for g in missing:
                t = time.perf_counter()
                f.update(case_features(F, s, float(c["pixel_A"]), [g], n_frames=a.frames))
                timing[g] = timing.get(g, 0.0) + time.perf_counter() - t
        cache.write_bytes(pickle.dumps((feats, timing)))
    print(f"features: {time.perf_counter() - t0:.1f} s for {len(cases)} series")
    errs = {g: sum("_error" in f[g] for f in feats) for g in groups}
    print("errors per group:", {g: e for g, e in errs.items() if e})
    for f in feats:
        for g in groups:
            if "_error" in f[g]:
                f[g] = {}
    # make every group have the same keys
    for g in groups:
        keys = sorted({k for f in feats for k in f[g]})
        for f in feats:
            f[g] = {k: f[g].get(k, np.nan) for k in keys}
    dev = [i for i, c in enumerate(cases) if c["origin"]]
    test = [i for i, c in enumerate(cases) if not c["origin"]]
    y = np.array([ORIGINS.index(cases[i]["origin"]) for i in dev])
    spec = [cases[i]["specimen"] for i in dev]
    fdev = [feats[i] for i in dev]

    rows = []
    if a.baseline_pred and Path(a.baseline_pred).exists():
        with open(a.baseline_pred) as fh:
            bp = {r["case"]: r["origin"] for r in csv.DictReader(fh)}
        pred = [bp[cases[i]["case"]] for i in dev]
        rows.append(dict(setting="kit public baseline (rules from registration)", model="rules",
                         **score([cases[i]["origin"] for i in dev], pred, spec)))
    # specimen prior alone: most common origin per specimen in the other dev cases
    pr = []
    for j, i in enumerate(dev):
        others = [cases[k]["origin"] for k in dev if k != i and cases[k]["specimen"] == spec[j]]
        pr.append(max(sorted(set(others)), key=others.count) if others else "sample")  # sorted: ties broken the same way every run
    rows.append(dict(setting="specimen only (most common origin, LOO)", model="-", **score(list(np.array(ORIGINS)[y]), pr, spec)))

    results = {}
    for kind in ("lr", "rf"):
        X, cols = matrix(fdev, groups)
        sc, P = evaluate(X, y, spec, kind)
        results[kind] = (sc, P)
        rows.append(dict(setting="ALL techniques + specimen prior", model=kind, **sc))
        sc2, _ = evaluate(X, y, spec, kind, prior=False)
        rows.append(dict(setting="ALL techniques, no specimen prior", model=kind, **sc2))
        for g in ([] if a.quick else groups):
            Xg, _ = matrix(fdev, [g])
            rows.append(dict(setting=f"only {g}", model=kind, **evaluate(Xg, y, spec, kind)[0]))
            Xm, _ = matrix(fdev, [h for h in groups if h != g])
            rows.append(dict(setting=f"all minus {g}", model=kind, **evaluate(Xm, y, spec, kind)[0]))
    with open(out / "ablation.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, ["setting", "model", "all", "contested", "final"])
        w.writeheader(); w.writerows(rows)
    for r in rows[:6]:
        print(r)

    best = max(results, key=lambda k: results[k][0]["final"])
    sc, P = results[best]
    sets, cov = conformal_sets(P, y, alpha=0.2)
    with open(out / "dev_loo_predictions.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["case", "specimen", "truth", "pred", "p_sample", "p_instrument", "p_beam", "set_80"])
        for j, i in enumerate(dev):
            w.writerow([cases[i]["case"], spec[j], cases[i]["origin"], ORIGINS[P[j].argmax()], *np.round(P[j], 3), "|".join(sets[j])])
    # final model on all dev, predict test
    X, cols = matrix(fdev, groups)
    Xt, _ = matrix([feats[i] for i in test], groups)
    m = make_model(best).fit(X, y)
    if out.resolve() == Path('results').resolve():  # the submitted model; frames-needed runs do not overwrite it
        import joblib
        Path('models').mkdir(exist_ok=True)
        joblib.dump(dict(model=m, columns=cols, groups=list(groups), origins=list(ORIGINS), transform='sign*log1p',
                         prior='apply_prior in scripts/evaluate.py', conformal_q=None), 'models/classifier_kit_dev.joblib')
    Pt = np.zeros((len(test), 3)); Pt[:, m.classes_] = m.predict_proba(Xt)
    Pt = apply_prior(Pt, [cases[i]["specimen"] for i in test])
    s_dev = 1 - P[np.arange(len(y)), y]
    q = np.sort(s_dev)[int(np.ceil((len(y) + 1) * 0.8)) - 1]
    with open(out / "predictions.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["case", "origin"])
        for j, i in enumerate(test):
            w.writerow([cases[i]["case"], ORIGINS[Pt[j].argmax()]])
    with open(out / "test_predictions_with_sets.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["case", "specimen", "origin", "p_sample", "p_instrument", "p_beam", "set_80", "not_sure"])
        for j, i in enumerate(test):
            st = [ORIGINS[k] for k in range(3) if 1 - Pt[j, k] <= q + 1e-12]
            w.writerow([cases[i]["case"], cases[i]["specimen"], ORIGINS[Pt[j].argmax()], *np.round(Pt[j], 3), "|".join(st), int(len(st) != 1)])
    summary = dict(best_model=best, dev_loo=sc, conformal_alpha=0.2, conformal_coverage_loo=cov,
                   mean_set_size=float(np.mean([len(s) for s in sets])), feature_seconds=timing, n_features=len(cols))
    if best == "lr":
        coef = np.abs(m[-1].coef_).max(0)
    else:
        coef = m.feature_importances_
    summary["top_features"] = [f"{g}:{k}" for (g, k) in np.array(cols, dtype=object)[np.argsort(coef)[::-1][:12]]]
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
