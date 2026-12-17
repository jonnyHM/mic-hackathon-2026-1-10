"""Bonus (kind of change and onset frame) on the kit's own series, not only on our simulations.

The kind and onset models are trained only on our 800 generated series (labels known there) and applied to the
kit's 30 labelled dev and 60 test series, which come from the organisers' own generator.
- Kind: scored on kit dev through the origin it implies (focus/astigmatism/drift/detector -> instrument,
  damage -> beam, sample -> sample), because the kit labels give the origin but not the kind.
- Onset: the kit gives no onset labels, so it is unscored on kit series. We show the frame-by-frame evidence
  (change beyond Poisson noise per step, drop in correlation per step, drift the stage log does not show) with
  the predicted onset, and report how often the predicted onset agrees with the step of largest change. On our
  own series, where the onset is known, the same agreement and the accuracy of that simple rule are reported
  for comparison. No kit images are shown, only derived numbers.

    python -m scripts.bonus_kit      (needs the feature caches of data/kit and data/sim/part*)

Writes results/bonus/{kit_dev_kind_onset.csv, kit_test_kind_onset.csv, step_evidence_kit_dev.csv, summary.json}
and figures/bonus_onset_kit.png.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestClassifier

from scripts.evaluate import apply_prior
from scripts.experiments import KINDS, columns, load, lr, to_X
from tem_origin.features import ORIGINS, align_all, expected_shift, g_poisson, load_series, refine, score, zncc

KIND2ORIGIN = dict(sample="sample", focus="instrument", astigmatism="instrument", drift="instrument",
                   detector="instrument", damage="beam")
NAVY, GREY, RED = "#1f3a68", "#8a8f98", "#b03a2e"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


def step_evidence(data_dir, case):
    """Per step k-1 -> k: change beyond Poisson noise (chi2 - 1), 1 - ZNCC of consecutive registered frames,
    and the size of the drift correction the stage log did not show (px), after the same registration as the
    features."""
    F, s = load_series(data_dir, case)
    e0 = expected_shift(s, float(case["pixel_A"]))
    e, d = refine(F, e0)
    A, _ = align_all(F, e)
    ctx = dict(A_log=align_all(F, e0)[0])
    g_poisson(F, A, ctx)
    dz = [1 - zncc(A[k - 1], A[k]) for k in range(1, len(A))]
    dd = [float(np.hypot(*(d[k] - d[k - 1]))) for k in range(1, len(A))]
    return np.array(ctx["chi_cons"]), np.array(dz), np.array(dd)


def main():
    out = Path("results/bonus"); out.mkdir(parents=True, exist_ok=True); Path("figures").mkdir(exist_ok=True)
    kc, kf = load("data/kit")
    sims = [load(p) for p in sorted(Path("data/sim").glob("part*")) if (p / "features_n5.pkl").exists()]
    sc_, sf = sum([s[0] for s in sims], []), sum([s[1] for s in sims], [])
    cols = columns([kf, sf])
    Xk, Xs = to_X(kf, cols), to_X(sf, cols)
    yk_kind = np.array([KINDS.index(c["kind"]) for c in sc_])
    inst = np.array([c["origin"] == "instrument" for c in sc_])
    on = np.array([c["onset"] for c in sc_])
    mk = lr().fit(Xs, yk_kind)
    mo = RandomForestClassifier(300, min_samples_leaf=2, random_state=0).fit(Xs[inst], on[inst])
    Pk = mk.predict_proba(Xk)
    kind = np.array([KINDS[mk.classes_[i]] for i in Pk.argmax(1)])
    onset = mo.predict(Xk)
    dev = [i for i, c in enumerate(kc) if c["origin"]]
    test = [i for i, c in enumerate(kc) if not c["origin"]]

    # 1. kind, scored on kit dev through the origin it implies (with the kit's specimen prior, as for origin)
    P_or = np.zeros((len(kc), 3))
    for j, kn in enumerate(mk.classes_):
        P_or[:, ORIGINS.index(KIND2ORIGIN[KINDS[kn]])] += Pk[:, j]
    spec = [kc[i]["specimen"] for i in dev]
    P_or_dev = apply_prior(P_or[dev], spec)
    truth = [kc[i]["origin"] for i in dev]
    pred = [ORIGINS[k] for k in P_or_dev.argmax(1)]
    def kind_within(i, o):  # most probable kind among those that belong to origin o
        ok = [j for j, kn in enumerate(mk.classes_) if KIND2ORIGIN[KINDS[kn]] == o]
        return KINDS[mk.classes_[max(ok, key=lambda j: Pk[i, j])]]
    kind_dev = [kind_within(i, p) for i, p in zip(dev, pred)]
    s_kind = score(truth, pred, spec)
    acc_kind = float(np.mean([t == p for t, p in zip(truth, pred)]))

    # 2. onset: step evidence on kit dev; agreement of the model onset with the step of largest change
    ev_rows, agree, rule_ok_sim, clean_kit = [], [], [], []
    for i in dev:
        chi, dz, dd = step_evidence("data/kit", kc[i])
        for k in range(len(chi)):
            ev_rows.append(dict(case=kc[i]["case"], origin=kc[i]["origin"], step=f"{k}->{k + 1}", chi_minus_1=round(chi[k], 4),
                                one_minus_zncc=round(dz[k], 5), unlogged_drift_px=round(dd[k], 4)))
        if kc[i]["origin"] == "instrument":
            agree.append(int(onset[i]) == int(np.argmax(chi)) + 1)
            cp = np.clip(chi, 0, None)
            if cp.max() / (cp.sum() + 1e-9) > 0.6:  # one clear jump: the onset can be read off the evidence
                clean_kit.append(int(onset[i]) - (int(np.argmax(chi)) + 1))
    # same rule on our own instrument series, where the onset is known (a calibration of the agreement number)
    sim_inst = [c for c in sc_ if c["origin"] == "instrument"]
    from sklearn.model_selection import cross_val_predict
    Po_cv = cross_val_predict(RandomForestClassifier(300, min_samples_leaf=2, random_state=0), Xs[inst], on[inst], cv=5)
    inst_idx = np.flatnonzero(inst)
    agree_sim, model_ok_sim, clean_sim = [], [], []
    rng = np.random.default_rng(0)
    pick = rng.choice(len(sim_inst), size=min(90, len(sim_inst)), replace=False)
    for j in pick:
        c = sim_inst[j]
        folder = Path("data/sim") / ("part" + c["case"][3:].split("-")[0])
        chi, _, _ = step_evidence(folder, c)
        rule_ok_sim.append(int(np.argmax(chi)) + 1 == c["onset"])
        po = int(Po_cv[list(inst_idx).index(sc_.index(c))])
        agree_sim.append(po == int(np.argmax(chi)) + 1); model_ok_sim.append(po == c["onset"])
        cp = np.clip(chi, 0, None); clean = cp.max() / (cp.sum() + 1e-9) > 0.6
        clean_sim.append(dict(clean=bool(clean), rule=int(np.argmax(chi)) + 1 == c["onset"], model=po == c["onset"],
                              model_pm1=abs(po - c["onset"]) <= 1))

    with open(out / "kit_dev_kind_onset.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["case", "specimen", "origin_true", "origin_from_kind", "kind", "onset_frame", "p_kind"])
        for j, i in enumerate(dev):
            w.writerow([kc[i]["case"], spec[j], truth[j], pred[j], kind_dev[j],
                        int(onset[i]) if pred[j] == "instrument" else ("0" if pred[j] == "beam" else ""), round(float(Pk[i].max()), 3)])
    with open(out / "kit_test_kind_onset.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["case", "specimen", "kind", "onset_frame", "p_kind"])
        for i in test:
            w.writerow([kc[i]["case"], kc[i]["specimen"], kind[i], int(onset[i]) if KIND2ORIGIN[kind[i]] == "instrument" else "",
                        round(float(Pk[i].max()), 3)])
    with open(out / "step_evidence_kit_dev.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, list(ev_rows[0])); w.writeheader(); w.writerows(ev_rows)
    inst_dev = [j for j, i in enumerate(dev) if truth[j] == "instrument"]
    summ = dict(
        kind_model_trained_on=f"{len(sc_)} of our generated series",
        kit_dev_origin_from_kind=s_kind, kit_dev_origin_from_kind_accuracy=acc_kind,
        kit_dev_instrument_kinds={k: int(sum(kind_dev[j] == k for j in inst_dev)) for k in KINDS},
        kit_dev_instrument_called_instrument=int(sum(pred[j] == "instrument" for j in inst_dev)),
        onset_scored_on_kit=False,
        kit_dev_instrument_onset_agrees_with_largest_step=f"{sum(agree)}/{len(agree)}",
        sim_largest_step_rule_exact=float(np.mean(rule_ok_sim)), sim_rule_n=len(rule_ok_sim),
        sim_model_onset_exact_same_series=float(np.mean(model_ok_sim)),
        sim_model_agrees_with_largest_step=float(np.mean(agree_sim)),
        sim_clean_jump_n=int(sum(r["clean"] for r in clean_sim)),
        sim_clean_jump_rule_exact=float(np.mean([r["rule"] for r in clean_sim if r["clean"]])),
        sim_clean_jump_model_exact=float(np.mean([r["model"] for r in clean_sim if r["clean"]])),
        sim_clean_jump_model_within1=float(np.mean([r["model_pm1"] for r in clean_sim if r["clean"]])),
        kit_dev_clean_jump_n=len(clean_kit),
        kit_dev_clean_jump_model_minus_jump_frame=clean_kit,
        kit_dev_onset_predictions={kc[i]["case"]: int(onset[i]) for j, i in enumerate(dev) if truth[j] == "instrument"},
    )
    (out / "summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))

    # figure: per-step evidence for the 10 kit dev instrument cases, predicted onset marked (numbers, no images)
    ev = {}
    for r in ev_rows:
        ev.setdefault(r["case"], []).append(r)
    cases = [kc[dev[j]]["case"] for j in inst_dev]
    fig, axes = plt.subplots(2, 5, figsize=(11, 4.4), sharex=True)
    for ax, cs in zip(axes.ravel(), cases):
        rr = ev[cs]; x = np.arange(1, len(rr) + 1)
        chi = np.array([r["chi_minus_1"] for r in rr])
        ax.bar(x, np.clip(chi, 0, None), color=GREY, width=0.6)
        i = [k for k in dev if kc[k]["case"] == cs][0]
        j = dev.index(i)
        if pred[j] == "instrument":
            ax.bar([int(onset[i])], [max(chi[int(onset[i]) - 1], 0)], color=NAVY, width=0.6)
            lab = f"{kind_dev[j]}, onset {int(onset[i])}"
        else:
            lab = f"called {pred[j]}"
        ax.set_title(f"{cs} ({kc[i]['specimen']})\n{lab}", fontsize=8, color="black" if pred[j] == "instrument" else RED)
        ax.set_xticks(x)
    for ax in axes[1]:
        ax.set_xlabel("change into frame")
    for ax in axes[:, 0]:
        ax.set_ylabel("change beyond\nshot noise (chi2 - 1)")
    fig.suptitle("Kit dev series labelled 'instrument': change per step and our predicted onset (blue). "
                 "Onset is unscored: the kit gives no onset labels.", fontsize=9, x=0.01, ha="left")
    fig.text(0.01, 0.01, "Source: jonnyHM/mic-hackathon-2026-1-10, results/bonus/step_evidence_kit_dev.csv, "
             "kit_dev_kind_onset.csv. Models trained only on our generated series. Red title = kind model gives another origin.",
             fontsize=6.5, color=GREY)
    fig.tight_layout(rect=(0, 0.04, 1, 0.93)); fig.savefig("figures/bonus_onset_kit.png", dpi=200); plt.close(fig)


if __name__ == "__main__":
    main()
