"""Workflow figure for the 2-page summary (figures/summary_workflow.png).

Panels 1-2 illustrate the first steps on our own simulated graphene series, cut from
figures/example_series_sim.png (the simulated arrays in data/sim are git-ignored).
Panel 3 is a schematic. Panels 4-6 plot measured results: results/ablation.md (single-technique scores),
results/dev_loo_predictions.csv (leave-one-out probabilities) and
the same file for answered cases vs accuracy.

Run: python -m scripts.make_summary_figures
"""
import csv
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
NAVY, GREY, ORANGE = "#1f3a68", "#8a8a8a", "#d9822b"

# tile boxes in example_series_sim.png (rows: sample, instrument, beam; columns: t = 0..8 s)
COLS = [(547, 729), (757, 940), (968, 1150), (1178, 1360), (1388, 1570)]
ROWS = [(203, 385), (479, 661), (755, 937)]


def tiles():
    a = np.asarray(Image.open(FIG / "example_series_sim.png").convert("L")).astype(float)
    m = 4  # skip the axis lines
    n = min(min(r1 - r0, c1 - c0) for r0, r1 in ROWS for c0, c1 in COLS) - 2 * m
    return [[a[r0 + m:r0 + m + n, c0 + m:c0 + m + n] for c0, c1 in COLS] for r0, r1 in ROWS]


def main():
    T = tiles()
    fig, axs = plt.subplots(1, 6, figsize=(7.2, 1.75))
    plt.rcParams.update({"font.size": 6})

    # 1 align: first and last frame of the instrument series
    ax = axs[0]
    ax.imshow(np.hstack([T[1][0], np.full((T[1][0].shape[0], 6), 255), T[1][4]]), cmap="gray")
    ax.set_title("1 Align", fontsize=7, loc="left"); ax.set_xlabel("frame 1 | frame 5", fontsize=6)

    # 2 real change vs counting noise: smoothed difference map
    ax = axs[1]
    d = gaussian_filter(T[1][4], 1) - gaussian_filter(T[1][0], 1)
    ax.imshow(np.abs(d), cmap="magma")
    ax.set_title("2 Change map", fontsize=7, loc="left"); ax.set_xlabel("|frame 5 - frame 1|", fontsize=6)

    # 3 step or ramp: the two patterns the cumulative-sum test separates (schematic, not data)
    ax = axs[2]
    f = np.arange(1, 6)
    ax.plot(f, [0, 0, 1, 1, 1], "o-", ms=2, lw=1, color=NAVY, label="step: setting changed")
    ax.plot(f, [0, 0.25, 0.5, 0.75, 1], "o-", ms=2, lw=1, color=ORANGE, label="ramp: dose damage")
    ax.set_xticks(f); ax.set_yticks([]); ax.set_ylim(-0.05, 1.45)
    ax.legend(fontsize=4.5, frameon=False, loc="upper left")
    ax.set_title("3 Step or ramp", fontsize=7, loc="left"); ax.set_xlabel("frame", fontsize=6)
    ax.set_ylabel("change (schematic)", fontsize=5.5)

    # 4 features: single-technique scores (measured, leave-one-out)
    ax = axs[3]
    rows = []
    for line in open(ROOT / "results/ablation.md"):
        m = re.match(r"\| (\w+) \| ([\d.]+) \|", line)
        if m:
            rows.append((m.group(1), float(m.group(2))))
    names = {"cusum": "CUSUM", "icgn": "IC-GN", "zncc": "ZNCC", "detector": "detector"}
    top = rows[:4]
    ax.barh(range(len(top))[::-1], [s for _, s in top], color=NAVY, height=0.6)
    ax.axvline(51.2, color=GREY, lw=0.8, ls="--")
    ax.set_yticks(range(len(top))[::-1]); ax.set_yticklabels([names.get(n, n) for n, _ in top], fontsize=5.5)
    ax.set_xlim(0, 80)
    ax.set_title("4 Features", fontsize=7, loc="left"); ax.set_xlabel("score alone (dashed: kit)", fontsize=5.5)

    # 5 classify: leave-one-out probabilities, one dev case per true origin
    ax = axs[4]
    P = list(csv.DictReader(open(ROOT / "results/dev_loo_predictions.csv")))
    pick = []
    for t in ("sample", "instrument", "beam"):
        r = max((r for r in P if r["truth"] == t and r["pred"] == t), key=lambda r: float(r["p_" + t]))
        pick.append(r)
    left = np.zeros(3)
    for k, c in (("sample", "#4c9a6a"), ("instrument", NAVY), ("beam", ORANGE)):
        v = np.array([float(r["p_" + k]) for r in pick])
        ax.barh(range(3)[::-1], v, left=left, color=c, height=0.6, label=k)
        left += v
    ax.set_yticks(range(3)[::-1]); ax.set_yticklabels([r["case"].replace("case-", "case ") for r in pick], fontsize=5.5)
    ax.set_xlim(0, 1); ax.legend(fontsize=4.5, frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0),
                                 handlelength=0.8, columnspacing=0.6)
    ax.set_title("5 Classify", fontsize=7, loc="left", pad=11); ax.set_xlabel("probability", fontsize=6)

    # 6 not sure: answer only when the top leave-one-out probability reaches a threshold
    ax = axs[5]
    pmax = np.array([max(float(r["p_" + k]) for k in ("sample", "instrument", "beam")) for r in P])
    ok = np.array([r["truth"] == r["pred"] for r in P])
    kept, acc = [], []
    for th in (0.0, 0.5, 0.6, 0.7, 0.8):
        kept.append(int((pmax >= th).sum())); acc.append(100 * ok[pmax >= th].mean())
    ax.plot(kept, acc, "o-", ms=2, lw=1, color=NAVY)
    ax.set_xlim(32, 10); ax.set_ylim(70, 102)
    ax.set_title("6 Not sure", fontsize=7, loc="left"); ax.set_xlabel("cases answered", fontsize=6)
    ax.set_ylabel("right (%)", fontsize=5.5)

    for ax in axs[:2]:
        ax.set_xticks([]); ax.set_yticks([])
    for ax in axs[2:]:
        ax.tick_params(labelsize=5, length=2)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.tight_layout(pad=0.3, w_pad=0.6)
    fig.savefig(FIG / "summary_workflow.png", dpi=250)
    print("picked", [r["case"] for r in pick], "kept/acc", list(zip(kept, acc)))


if __name__ == "__main__":
    main()
