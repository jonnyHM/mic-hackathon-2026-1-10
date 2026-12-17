"""Challenge 1.10, second round: our own simulated training series, leave-one-specimen-out, the unlabelled test
series, a 'not sure' threshold, an explainable rule tree, artifact kind and onset frame, and the class-balance
correction.

    python -m scripts.experiments --kit data/kit --sim data/sim --out results/round2

Reads the feature caches (features_n5.pkl) written by scripts/evaluate.py (kit) and scripts/cache_features.py
(each data/sim/part*). Every score is the kit's 'final' score on the 30 labelled kit dev cases.

The submitted round-2 numbers come from the simulated series behind results/round2/sim_features.csv.gz. To rebuild them
without simulating, pass that table (copy it first: the run rewrites it):

    cp results/round2/sim_features.csv.gz sim_features_submitted.csv.gz
    python -m scripts.experiments --sim-features sim_features_submitted.csv.gz

A fresh simulation (scripts/simulate.py) draws different random series and gives somewhat different scores.
"""
from __future__ import annotations

import argparse
import csv
import json
import pickle
import warnings
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from tem_origin.features import GROUPS, ORIGINS, load_cases, score
from scripts.evaluate import NEVER_BEAM, ONLY_BEAM, apply_prior, tf

warnings.filterwarnings("ignore")
KINDS = ("sample", "focus", "astigmatism", "drift", "detector", "damage")


def load(folder):
    folder = Path(folder)
    cases = load_cases(folder)
    lab = folder / "dev_labels.csv"
    extra = {}
    if lab.exists():
        with open(lab) as fh:
            extra = {r["case"]: r for r in csv.DictReader(fh)}
    for c in cases:
        e = extra.get(c["case"], {})
        c["kind"] = e.get("kind"); c["onset"] = int(e["onset"]) if e.get("onset") not in (None, "") else None
    feats, _ = pickle.loads((folder / "features_n5.pkl").read_bytes())
    return cases, feats


def columns(feats_list):
    cols = []
    for g in GROUPS:
        keys = sorted({k for feats in feats_list for f in feats for k in f.get(g, {}) if not k.startswith("_")})
        cols += [(g, k) for k in keys]
    return cols


def to_X(feats, cols):
    X = np.array([[f.get(g, {}).get(k, np.nan) for g, k in cols] for f in feats], float)
    return np.nan_to_num(tf(X), nan=0.0, posinf=0.0, neginf=0.0)


def lr(C=0.3):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000))


def proba(m, X):
    P = np.zeros((len(X), 3)); P[:, m.classes_] = m.predict_proba(X)
    return P


def sc(y, P, spec):
    return score([ORIGINS[k] for k in y], [ORIGINS[k] for k in P.argmax(1)], spec)


def balanced(P, spec):
    """Assign labels so each origin gets n/3 cases (kit README: classes balanced), maximising sum log p.
    Respects the specimen prior through P (zeros stay zeros)."""
    n = len(P)
    per = [n // 3 + (1 if i < n % 3 else 0) for i in range(3)]
    slots = np.concatenate([[k] * per[k] for k in range(3)])
    cost = -np.log(np.clip(P[:, slots], 1e-9, None))
    r, c = linear_sum_assignment(cost)
    out = np.zeros(n, int); out[r] = slots[c]
    Q = np.zeros_like(P); Q[np.arange(n), out] = 1
    return Q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kit", default="data/kit")
    ap.add_argument("--sim", default="data/sim")
    ap.add_argument("--out", default="results/round2")
    ap.add_argument("--sim-features", default=None,
                    help="use a saved sim_features.csv.gz (already transformed) instead of data/sim feature caches")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    kc, kf = load(a.kit)
    dev = [i for i, c in enumerate(kc) if c["origin"]]; test = [i for i, c in enumerate(kc) if not c["origin"]]
    if a.sim_features:
        import pandas as pd
        d = pd.read_csv(a.sim_features)
        cols = [tuple(c.split(":", 1)) for c in d.columns if ":" in c]
        Xs = d[[f"{g}:{k}" for g, k in cols]].to_numpy(float)
        sc_ = [dict(origin=r.origin, specimen=r.specimen, kind=r.kind, onset=None if pd.isna(r.onset) else int(r.onset))
               for r in d.itertuples()]
    else:
        parts = sorted(Path(a.sim).glob("part*"))
        missing = [str(p) for p in parts if not (p / "features_n5.pkl").exists()]
        if not parts or missing:
            raise SystemExit(f"simulated features missing in {missing or a.sim}: run scripts.simulate and "
                             "scripts.cache_features for every part first (or pass --sim-features)")
        sims = [load(p) for p in parts]
        n = sum(len(s[0]) for s in sims)
        print(f"using {n} simulated series from {len(parts)} parts")
        if n != 800:
            print(f"WARNING: the documented round 2 uses 800 simulated series, found {n}")
        sc_, sf = sum([s[0] for s in sims], []), sum([s[1] for s in sims], [])
        cols = columns([kf, sf])
        Xs = to_X(sf, cols)
    Xk = to_X(kf, cols)
    yk = np.array([ORIGINS.index(kc[i]["origin"]) for i in dev]); Xd = Xk[dev]; Xt = Xk[test]
    spec = [kc[i]["specimen"] for i in dev]; spec_t = [kc[i]["specimen"] for i in test]
    ys = np.array([ORIGINS.index(c["origin"]) for c in sc_]); spec_s = [c["specimen"] for c in sc_]
    rows = []

    def add(name, P, note=""):
        s = sc(yk, P, spec); rows.append(dict(setting=name, **s, note=note)); print(name, s, note)
        return s

    def loo(Xtr_extra=None, ytr_extra=None, w_extra=1.0, transform=None, C=0.3):
        P = np.zeros((len(yk), 3))
        for i in range(len(yk)):
            tr = np.arange(len(yk)) != i
            X1, y1 = Xd[tr], yk[tr]
            w = np.ones(len(y1))
            if Xtr_extra is not None:
                X1 = np.vstack([X1, Xtr_extra]); y1 = np.r_[y1, ytr_extra]; w = np.r_[w, np.full(len(ytr_extra), w_extra)]
            m = lr(C).fit(X1, y1, logisticregression__sample_weight=w)
            P[i] = proba(m, Xd[i:i + 1])[0]
        return apply_prior(P, spec)

    # 0. reference: kit dev only (round 1)
    P0 = loo(); add("round 1: LR on 29 kit dev cases (LOO)", P0)
    # 1. our simulated series
    m = lr().fit(Xs, ys)
    P1 = apply_prior(proba(m, Xd), spec)
    import joblib
    Path('models').mkdir(exist_ok=True)
    joblib.dump(dict(model=m, columns=cols, origins=list(ORIGINS), transform='sign*log1p', trained_on=f'{len(ys)} simulated series'),
                'models/classifier_sim_only.joblib')
    import pandas as pd
    pd.DataFrame(Xs, columns=[f'{g}:{k}' for g, k in cols]).assign(origin=[ORIGINS[k] for k in ys], specimen=spec_s,
        kind=[c['kind'] for c in sc_], onset=[c['onset'] for c in sc_]).to_csv(out / 'sim_features.csv.gz', index=False, float_format='%.5g')
    add(f"1. train on our {len(ys)} simulated series only, test on 30 kit dev", P1, "no kit label used: a true held-out score")
    for w in (0.1, 0.3, 1.0):
        P = loo(Xs, ys, w_extra=w)
        add(f"1. LOO: 29 kit dev + {len(ys)} simulated (weight {w})", P)
    # simulated-only self-check (5-fold on sim): how separable our own classes are
    from sklearn.model_selection import cross_val_predict
    Ps = np.zeros((len(ys), 3)); Ps[:, :] = cross_val_predict(lr(), Xs, ys, cv=5, method="predict_proba")
    rows.append(dict(setting="(sim only, 5-fold CV on simulated series)", **score([ORIGINS[k] for k in ys], [ORIGINS[k] for k in apply_prior(Ps, spec_s).argmax(1)], spec_s), note="our own data"))
    # 2. leave-one-specimen-out (kit dev; with and without sim of the other specimens)
    for use_sim in (False, True):
        P = np.zeros((len(yk), 3))
        for sp in sorted(set(spec)):
            te = np.array([s == sp for s in spec]); tr = ~te
            X1, y1 = Xd[tr], yk[tr]
            if use_sim:
                ok = np.array([s != sp for s in spec_s]); X1 = np.vstack([X1, Xs[ok]]); y1 = np.r_[y1, ys[ok]]
            m = lr().fit(X1, y1)
            P[te] = proba(m, Xd[te])
        P = apply_prior(P, spec)
        add(f"2. leave-one-specimen-out, train kit dev{' + sim' if use_sim else ''} of other specimens", P)
    # 3. unlabelled test: transductive scaling + self-training
    P = np.zeros((len(yk), 3))
    for i in range(len(yk)):
        tr = np.arange(len(yk)) != i
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        ssc = StandardScaler().fit(np.vstack([Xd, Xt]))
        X1, y1 = ssc.transform(Xd[tr]), yk[tr]
        clf = LogisticRegression(C=0.3, max_iter=5000).fit(X1, y1)
        for _ in range(3):  # add confident test pseudo-labels
            Pt = apply_prior(proba(clf, ssc.transform(Xt)), spec_t)
            keep = Pt.max(1) > 0.8
            clf = LogisticRegression(C=0.3, max_iter=5000).fit(np.vstack([X1, ssc.transform(Xt[keep])]), np.r_[y1, Pt[keep].argmax(1)])
        P[i] = proba(clf, ssc.transform(Xd[i:i + 1]))[0]
    P3 = apply_prior(P, spec)
    add("3. LOO with scaling on dev + 60 unlabelled test and self-training (p > 0.8)", P3)
    # class balance correction on the round-1 LOO probabilities and on the best
    add("polish: round 1 + balanced assignment (10/10/10)", balanced(P0, spec))
    results = {r["setting"]: r for r in rows}
    cand = {k: v for k, v in results.items() if k.startswith(("round 1", "1.", "3."))}
    best_name = max(cand, key=lambda k: cand[k]["final"])
    print("best:", best_name)
    # 4. 'not sure': abstain below a max-probability threshold; accuracy of the kept cases vs share kept
    ns = []
    Pb = {"round 1": P0, "1. sim only": P1}
    for name, P in Pb.items():
        for t in (0.0, 0.5, 0.6, 0.7, 0.8):
            keep = P.max(1) >= t
            acc = float((P[keep].argmax(1) == yk[keep]).mean()) if keep.any() else float("nan")
            ns.append(dict(model=name, threshold=t, kept=int(keep.sum()), accuracy_kept=round(acc, 3)))
    # polish: rule tree (depth 3) on sim + kit dev, LOO on kit dev; rules text from the tree fit on all
    from sklearn.tree import DecisionTreeClassifier, export_text
    names = [f"{g}:{k}" for g, k in cols]
    Pt3 = np.zeros((len(yk), 3))
    for i in range(len(yk)):
        tr = np.arange(len(yk)) != i
        t = DecisionTreeClassifier(max_depth=3, min_samples_leaf=10, random_state=0).fit(np.vstack([Xd[tr], Xs]), np.r_[yk[tr], ys])
        Pt3[i] = proba(t, Xd[i:i + 1])[0]
    add("polish: rule tree depth 3 (kit dev + sim), LOO", apply_prior(Pt3 + 1e-6, spec))
    tree = DecisionTreeClassifier(max_depth=3, min_samples_leaf=10, random_state=0).fit(np.vstack([Xd, Xs]), np.r_[yk, ys])
    rules = export_text(tree, feature_names=names, class_names=list(ORIGINS))
    (out / "rule_tree.txt").write_text("Features are sign(x)*log(1+|x|) of the values in tem_origin/features.py.\n\n" + rules)
    # polish: artifact kind and onset (trained on sim, where we know them); checked by 5-fold CV on sim
    yk_kind = np.array([KINDS.index(c["kind"]) for c in sc_])
    Pk = cross_val_predict(lr(), Xs, yk_kind, cv=5)
    kind_acc = float((Pk == yk_kind).mean())
    inst = np.array([c["origin"] == "instrument" for c in sc_])
    on = np.array([c["onset"] for c in sc_])
    from sklearn.ensemble import RandomForestClassifier
    Po = cross_val_predict(RandomForestClassifier(300, min_samples_leaf=2, random_state=0), Xs[inst], on[inst], cv=5)
    onset_acc = float((Po == on[inst]).mean()); onset_pm1 = float((np.abs(Po - on[inst]) <= 1).mean())
    # final model = best setting; test predictions with kind, onset, set, balanced variant
    if best_name.startswith("1. LOO"):
        w = float(best_name.split("weight ")[1].rstrip(")"))
        mfin = lr().fit(np.vstack([Xd, Xs]), np.r_[yk, ys], logisticregression__sample_weight=np.r_[np.ones(len(yk)), np.full(len(ys), w)])
    elif best_name.startswith("1. train"):
        mfin = lr().fit(Xs, ys)
    else:
        mfin = lr().fit(Xd, yk)
    Pt = apply_prior(proba(mfin, Xt), spec_t)
    Pbal = balanced(Pt, spec_t)
    mk = lr().fit(Xs, yk_kind); kind_t = mk.predict(Xt)
    mo = RandomForestClassifier(300, min_samples_leaf=2, random_state=0).fit(Xs[inst], on[inst]); on_t = mo.predict(Xt)
    with open(out / "test_predictions.csv", "w", newline="") as fh:
        w_ = csv.writer(fh)
        w_.writerow(["case", "specimen", "origin", "origin_balanced", "p_sample", "p_instrument", "p_beam", "not_sure",
                     "kind", "onset_frame"])
        for j, i in enumerate(test):
            o = ORIGINS[Pt[j].argmax()]
            kind = KINDS[kind_t[j]]
            w_.writerow([kc[i]["case"], spec_t[j], o, ORIGINS[Pbal[j].argmax()], *np.round(Pt[j], 3), int(Pt[j].max() < 0.6),
                         kind if o == "instrument" else ("damage" if o == "beam" else "none"),
                         int(on_t[j]) if o == "instrument" else ""])
    for name, PP in (("predictions.csv", Pt), ("predictions_balanced.csv", Pbal)):
        with open(out / name, "w", newline="") as fh:
            w_ = csv.writer(fh); w_.writerow(["case", "origin"])
            for j, i in enumerate(test):
                w_.writerow([kc[i]["case"], ORIGINS[PP[j].argmax()]])
    with open(out / "scores.csv", "w", newline="") as fh:
        w_ = csv.DictWriter(fh, ["setting", "all", "contested", "final", "note"]); w_.writeheader(); w_.writerows(rows)
    with open(out / "not_sure.csv", "w", newline="") as fh:
        w_ = csv.DictWriter(fh, list(ns[0])); w_.writeheader(); w_.writerows(ns)
    summ = dict(n_sim=len(ys), sim_by_origin={o: int((ys == k).sum()) for k, o in enumerate(ORIGINS)}, best=best_name,
                kind_acc_sim_cv=kind_acc, onset_exact_sim_cv=onset_acc, onset_within1_sim_cv=onset_pm1,
                test_counts={o: int((Pt.argmax(1) == k).sum()) for k, o in enumerate(ORIGINS)},
                test_not_sure=int((Pt.max(1) < 0.6).sum()))
    (out / "summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1)); print(rules)


if __name__ == "__main__":
    main()
