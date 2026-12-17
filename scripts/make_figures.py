"""Figures for the 1.10 summary and video (from results/*.json|csv; example series from our own TEM-view
simulations in data/sim, never from the kit's data).

    python scripts/make_figures.py
"""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

NAVY, GREY, LIGHT = "#1f3a68", "#8a8f98", "#c9d3e6"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
out = Path("figures"); out.mkdir(exist_ok=True)
stats = json.load(open("results/stats.json"))
scores = {r["setting"]: float(r["final"]) for r in csv.DictReader(open("results/round2/scores.csv"))}
SRC = "Source: jonnyHM/mic-hackathon-2026-1-10, "

# 1. headline scores
lab = ["Kit baseline\n(rules)", "Ours, trained on\nour 800 simulations\n(no kit labels)", "Ours, 5-fold CV\n(20 repeats)",
       "Ours, leave-one-out"]
val = [51.2, scores["1. train on our 800 simulated series only, test on 30 kit dev"], stats["cv5x20_mean_sd_min_max"][0],
       stats["loo_real"]["final"]]
err = [[0, 0, stats["cv5x20_mean_sd_min_max"][1], val[3] - stats["bootstrap_final_5_50_95"][0]],
       [0, 0, stats["cv5x20_mean_sd_min_max"][1], stats["bootstrap_final_5_50_95"][2] - val[3]]]
fig, ax = plt.subplots(figsize=(7, 3.6))
ax.bar(range(4), val, color=[GREY, NAVY, NAVY, NAVY], yerr=err, capsize=4, width=0.6)
for i, v in enumerate(val):
    ax.text(i, v / 2, f"{v:.1f}", ha="center", color="white", fontweight="bold")
ax.set_xticks(range(4)); ax.set_xticklabels(lab, fontsize=8.5)
ax.set_ylabel("Kit score (macro-F1 x 100)"); ax.set_ylim(0, 100)
ax.set_title("Sample, instrument or beam? Score on the 30 labelled kit cases", fontsize=10, loc="left")
fig.text(0.01, 0.01, SRC + "results/stats.json, results/round2/scores.csv.\nError bars: 5-fold = 1 SD; "
         "leave-one-out = bootstrap 90 % interval over cases.", fontsize=6.5, color=GREY)
fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(out / "scores.png", dpi=200); plt.close(fig)

# 2. ablation: each technique alone (logistic regression)
rows = [r for r in csv.DictReader(open("results/ablation.csv")) if r["model"] == "lr" and r["setting"].startswith("only ")]
names = {"cusum": "Step vs ramp (CUSUM)", "icgn": "IC-GN residual field", "zncc": "ZNCC match", "detector": "Detector checks",
         "unet": "Displacement network", "drift": "Unlogged drift", "fmellin": "Fourier-Mellin", "poisson": "Poisson change",
         "clahe": "CLAHE + ZNCC", "piv": "PIV", "rowscan": "Row offsets", "kalman": "Kalman prior",
         "dots": "Dot tracking", "edges": "Canny edges", "dis": "DIS optical flow", "fft": "Power spectrum",
         "intensity": "Mean intensity", "gp": "GP field"}
rows.sort(key=lambda r: float(r["final"]))
fig, ax = plt.subplots(figsize=(6.5, 5))
y = np.arange(len(rows))
ax.barh(y, [float(r["final"]) for r in rows], color=[NAVY if float(r["final"]) > 51.2 else LIGHT for r in rows])
ax.axvline(51.2, color=GREY, ls="--", lw=1); ax.text(51.8, -0.9, "kit baseline 51.2", color=GREY, fontsize=8)
ax.axvline(76.5, color=NAVY, ls=":", lw=1); ax.text(77, 2, "all together 76.5", color=NAVY, fontsize=8)
ax.set_yticks(y); ax.set_yticklabels([names.get(r["setting"].split()[-1], r["setting"]) for r in rows], fontsize=8.5)
ax.set_xlabel("Kit score with this technique alone (leave-one-out, 30 cases)"); ax.set_xlim(0, 100)
ax.set_title("Which techniques carry the result", fontsize=10, loc="left")
fig.text(0.01, 0.01, SRC + "results/ablation.csv. One case moves the score by 3-7 points.", fontsize=6.5, color=GREY)
fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(out / "ablation.png", dpi=200); plt.close(fig)

# 3. frames needed
fr = stats["frames_needed_loo"]
n = sorted(int(k) for k in fr)
fig, ax = plt.subplots(figsize=(5, 3.4))
ax.plot(n, [fr[str(k)]["final"] for k in n], "o-", color=NAVY)
for k in n:
    ax.text(k, fr[str(k)]["final"] + 3, f"{fr[str(k)]['final']:.1f}", ha="center", fontsize=8, color=NAVY)
ax.axhline(51.2, color=GREY, ls="--", lw=1); ax.text(2, 53, "kit baseline (5 frames)", color=GREY, fontsize=8)
ax.set_xticks(n); ax.set_xlabel("Frames used (2 s apart)"); ax.set_ylabel("Kit score (leave-one-out)"); ax.set_ylim(0, 100)
ax.set_title("How many frames decide a case", fontsize=10, loc="left")
fig.text(0.01, 0.01, SRC + "results/stats.json", fontsize=6.5, color=GREY)
fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(out / "frames_needed.png", dpi=200); plt.close(fig)

# 4. not sure
ns = [r for r in csv.DictReader(open("results/round2/not_sure.csv")) if r["model"] == "round 1"]
fig, ax = plt.subplots(figsize=(5, 3.4))
kept = [int(r["kept"]) for r in ns]; acc = [100 * float(r["accuracy_kept"]) for r in ns]
ax.plot(kept, acc, "o-", color=NAVY)
for r, k, a in zip(ns, kept, acc):
    ax.text(k, a + 1.5, f"p >= {r['threshold']}", ha="center", fontsize=7.5, color=NAVY)
ax.set_xlabel("Dev cases answered (of 30); the rest = 'not sure'"); ax.set_ylabel("Accuracy on answered cases (%)")
ax.set_ylim(70, 105); ax.invert_xaxis()
ax.set_title("Saying 'not sure' when the model is unsure", fontsize=10, loc="left")
fig.text(0.01, 0.01, SRC + "results/round2/not_sure.csv (leave-one-out probabilities)", fontsize=6.5, color=GREY)
fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(out / "not_sure.png", dpi=200); plt.close(fig)

# 5. example series (our own TEM-view simulations): one per origin, graphene
sim = Path("data/sim/part1")
if sim.exists():
    lab = {r["case"]: r for r in csv.DictReader(open(sim / "dev_labels.csv"))}
    cases = {r["case"]: r for r in csv.DictReader(open(sim / "cases.csv"))}
    pick = []
    for kind in ("sample", "focus", "damage"):
        c = next(k for k, r in lab.items() if r["kind"] == kind and cases[k]["specimen"] == "gr")
        pick.append((kind, c))
    fig, axs = plt.subplots(3, 5, figsize=(8, 5.2))
    title = {"sample": "sample: only the stage moves", "focus": "instrument: focus step", "damage": "beam: damage keeps growing"}
    for i, (kind, c) in enumerate(pick):
        F = np.load(sim / cases[c]["file"])["frames"].astype(float)
        lo, hi = np.percentile(F, [1, 99])
        for k in range(5):
            axs[i, k].imshow(F[k], cmap="gray", vmin=lo, vmax=hi); axs[i, k].set_xticks([]); axs[i, k].set_yticks([])
            if i == 0:
                axs[i, k].set_title(f"t = {2 * k} s", fontsize=8)
        axs[i, 0].set_ylabel(title[kind], fontsize=8, rotation=0, ha="right", va="center")
    fig.suptitle("Our simulated graphene series (TEM-view), 112 px, 0.27 A/px", fontsize=9, x=0.01, ha="left")
    fig.text(0.01, 0.01, SRC + "scripts/simulate.py; frames scaled per row", fontsize=6.5, color=GREY)
    fig.tight_layout(rect=(0.12, 0.03, 1, 0.96)); fig.savefig(out / "example_series_sim.png", dpi=200); plt.close(fig)
print("figures written")
