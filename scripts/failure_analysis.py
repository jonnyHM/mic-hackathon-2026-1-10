"""Per-class confusion matrix (leave-one-out, 30 labelled kit dev cases) and one failure case explained by the
logistic-regression contributions of its features. Figures show numbers only, never kit images
(the kit is "All Rights Reserved").

    python -m scripts.failure_analysis [--case case-031]

Writes results/confusion.csv, results/failure_<case>.csv, figures/confusion.png, figures/failure_<case>.png.
"""
from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts.evaluate import make_model, matrix
from tem_origin.features import DEFAULT_GROUPS, GROUPS, ORIGINS, load_cases

NAVY, GREY, RED = "#1f3a68", "#8a8f98", "#b03a2e"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
PLAIN = {  # plain-language labels for the figure (raw names stay in the CSV)
    "fft:ps_change_share": "power-spectrum change, share in one step",
    "kalman:kal_nu_last": "per-pixel surprise in last frame (Kalman)",
    "cusum:cus_last_over_max": "CUSUM still rising at the end (ramp)",
    "drift:dr_max": "largest residual drift",
    "fmellin:fm_resp_min": "worst Fourier-Mellin match",
    "cusum:cus_onset": "CUSUM onset frame",
    "fft:ps_band_mid": "power-spectrum change, mid frequencies",
    "fft:ps_band_hi": "power-spectrum change, high frequencies",
    "fft:ps_ellip": "power-spectrum ellipticity (astigmatism)",
    "poisson:chi_first_last": "change beyond shot noise, first vs last",
}
SRC = "Source: jonnyHM/mic-hackathon-2026-1-10, "


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/kit")
    ap.add_argument("--case", default="case-031")
    ap.add_argument("--loo", default="results/dev_loo_predictions.csv", help="leave-one-out predictions to tabulate")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    Path("figures").mkdir(exist_ok=True)

    # 1. confusion matrix from the submitted model's leave-one-out predictions
    d = pd.read_csv(a.loo)
    cm = pd.crosstab(pd.Categorical(d.truth, ORIGINS), pd.Categorical(d.pred, ORIGINS), dropna=False)
    cm.index.name, cm.columns.name = "truth", "predicted"
    Path(a.out).mkdir(parents=True, exist_ok=True); cm.to_csv(Path(a.out) / "confusion.csv")
    recall = np.diag(cm.values) / cm.values.sum(1)
    precision = np.diag(cm.values) / np.maximum(cm.values.sum(0), 1)
    fig, ax = plt.subplots(figsize=(4.6, 3.9))
    ax.imshow(cm.values, cmap="Blues", vmin=0, vmax=10)
    for i in range(3):
        for j in range(3):
            v = cm.values[i, j]
            ax.text(j, i, str(v), ha="center", va="center", color="white" if v > 5 else "black", fontsize=13)
    ax.set_xticks(range(3)); ax.set_xticklabels([f"{o}\n(precision {p:.0%})" for o, p in zip(ORIGINS, precision)], fontsize=8)
    ax.set_yticks(range(3)); ax.set_yticklabels([f"{o}\n(recall {r:.0%})" for o, r in zip(ORIGINS, recall)], fontsize=8)
    ax.set_xlabel("predicted"); ax.set_ylabel("true")
    ax.spines[:].set_visible(False)
    ax.set_title("Leave-one-out on 30 labelled kit cases", fontsize=10, loc="left")
    fig.text(0.01, 0.01, SRC + "results/dev_loo_predictions.csv", fontsize=6.5, color=GREY)
    fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig("figures/confusion.png", dpi=200); plt.close(fig)

    # 2. one failure: refit the model without that case (as in leave-one-out) and split its score into features
    cases = load_cases(Path(a.data))
    feats, _ = pickle.loads((Path(a.data) / "features_n5.pkl").read_bytes())
    dev = [i for i, c in enumerate(cases) if c["origin"]]
    ids = [cases[i]["case"] for i in dev]
    X, cols = matrix([feats[i] for i in dev], DEFAULT_GROUPS)
    y = np.array([ORIGINS.index(cases[i]["origin"]) for i in dev])
    k = ids.index(a.case)
    tr = np.arange(len(y)) != k
    m = make_model("lr").fit(X[tr], y[tr])
    sc, lr = m.named_steps["standardscaler"], m.named_steps["logisticregression"]
    z = sc.transform(X[k:k + 1])[0]
    truth, pred = y[k], int(np.argmax(m.predict_proba(X[k:k + 1])[0]))
    # contribution to the logit difference (predicted class minus true class)
    contrib = z * (lr.coef_[pred] - lr.coef_[truth])
    names = [f"{g}:{n}" for g, n in cols]
    df = pd.DataFrame(dict(feature=names, z=z, contribution=contrib)).sort_values("contribution", key=np.abs, ascending=False)
    df.to_csv(Path(a.out) / f"failure_{a.case}.csv", index=False, float_format="%.4f")
    top = df.head(10).iloc[::-1]
    p = m.predict_proba(X[k:k + 1])[0]
    fig, ax = plt.subplots(figsize=(7, 3.9))
    ax.barh([PLAIN.get(f, f) for f in top.feature], top.contribution, color=[RED if c > 0 else NAVY for c in top.contribution])
    ax.axvline(0, color=GREY, lw=0.8)
    ax.set_xlabel(f"pushes towards '{ORIGINS[pred]}' (right) or '{ORIGINS[truth]}' (left), logit units")
    spec = cases[dev[k]]["specimen"]
    fig.suptitle(f"Failure: {a.case} ({spec}) is '{ORIGINS[truth]}', called '{ORIGINS[pred]}' "
                 f"(p = {p[pred]:.2f} vs {p[truth]:.2f})", fontsize=10, x=0.01, ha="left")
    ax.tick_params(axis="y", labelsize=8)
    fig.text(0.01, 0.01, SRC + f"results/failure_{a.case}.csv; model refit without this case (leave-one-out).",
             fontsize=6.5, color=GREY)
    fig.tight_layout(rect=(0, 0.04, 1, 0.95)); fig.savefig(f"figures/failure_{a.case}.png", dpi=200); plt.close(fig)
    print(cm); print("recall", dict(zip(ORIGINS, recall.round(2))), "precision", dict(zip(ORIGINS, precision.round(2))))
    print(a.case, spec, "truth", ORIGINS[truth], "pred", ORIGINS[pred], p.round(3)); print(df.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
