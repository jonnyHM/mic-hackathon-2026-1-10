"""Local change maps per cause, on our own simulated series (never kit images).

For one simulated series per kind of change (sample, focus, astigmatism, unlogged drift, detector, beam damage)
the figure shows the local maps that TRACE reduces to numbers before classifying:
  - last frame, registered to frame 0 with the stage log (logged stage moves removed);
  - Kalman surprise: per-pixel normalised innovation nu^2 at the last step (change beyond shot noise);
  - IC-GN displacement 0 -> last on an 8 px grid, after the stage log (what the stage log does not explain);
  - power-spectrum change, log P(last) - log P(first) (focus and astigmatism change the rings);
  - detector check: rise of the robust pixel z-score, last frame minus first, in detector coordinates;
  - per-step curves: mean Kalman surprise and power-spectrum change per 2 s step (step or ramp).
The classifier is unchanged; this only visualises what it already measures.

    python -m scripts.local_maps            # writes figures/local_maps_sim.png and results/local_maps_sim.csv
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage

from tem_origin.features import (_icgn_pair, _ps, _robust_z, align_all, expected_shift, refine, zncc)

NAVY, GREY, RED = "#1f3a68", "#8a8a8a", "#b23a3a"
KINDS = [("sample", "sample: specimen changes"), ("focus", "instrument: focus step"),
         ("astigmatism", "instrument: astigmatism step"), ("drift", "instrument: unlogged drift"),
         ("detector", "instrument: detector defect"), ("damage", "beam: damage keeps growing")]


def pick_cases():
    """One case per kind: the one with the most counts per pixel (clearest picture), parts 1-4."""
    out = {}
    for part in sorted(Path("data/sim").glob("part*")):
        lab = list(csv.DictReader(open(part / "dev_labels.csv")))
        cs = {r["case"]: r for r in csv.DictReader(open(part / "cases.csv"))}
        for r in lab:
            c = cs[r["case"]]
            k = r["kind"]
            if k not in out or float(c["counts_per_px"]) > float(out[k][1]["counts_per_px"]):
                out[k] = (part, c, r)
    return out


def maps(F, stage_nm, pixel_A):
    F = F.astype(float)
    e = expected_shift(stage_nm, pixel_A)
    e_ref, drift = refine(F, e)
    A, _ = align_all(F, e)              # stage log only: unlogged drift stays visible
    s = [a.mean() for a in A]
    Y = [a * (s[0] / m) for a, m in zip(A, s)]
    # Kalman surprise (same filter as g_kalman), keep the last-step map
    x = ndimage.gaussian_filter(Y[0], 1.0); P = np.clip(Y[0], 1, None) / 9.0; q = 0.0
    nus, nu_maps = [], []
    for k in range(1, len(Y)):
        R = np.clip(Y[k], 1, None)
        nu2 = (Y[k] - x) ** 2 / (P + q + R)
        nus.append(float(nu2.mean() - 1)); nu_maps.append(nu2)
        K = (P + q) / (P + q + R); x = x + K * (Y[k] - x); P = (1 - K) * (P + q)
        if k == 1:
            q = max(0.0, float(((Y[1] - Y[0]) ** 2 - Y[0] - Y[1]).mean()) / 2)
    # IC-GN 0 -> last (same settings as g_icgn)
    a = ndimage.gaussian_filter(A[0] / A[0].mean(), 0.7); b = ndimage.gaussian_filter(A[-1] / A[-1].mean(), 0.7)
    p, z, conv, X, Yg = _icgn_pair(a, b)
    U = p[:, 0].reshape(X.shape); V = p[:, 3].reshape(X.shape)
    bad = ~(np.isfinite(U) & np.isfinite(V) & (np.abs(U) < 6) & (np.abs(V) < 6))
    U[bad] = np.nan; V[bad] = np.nan
    # power spectrum change and per-step spectrum change
    Ps = [_ps(f) for f in F]
    n = F.shape[1]
    ky, kx = np.meshgrid(np.arange(n) - n // 2, np.arange(n) - n // 2, indexing="ij")
    r = np.hypot(kx, ky) / (n / 2)
    dps = ndimage.gaussian_filter(np.log(Ps[-1] + 1e-9) - np.log(Ps[0] + 1e-9), 1.5)
    lp = [np.log(Pk[(r > 0.05) & (r < 0.9)] + 1e-9) for Pk in Ps]
    ps_steps = [1 - zncc(lp[k - 1], lp[k]) for k in range(1, len(lp))]
    # detector: robust z-score rise in detector coordinates
    det = np.abs(_robust_z(F[-1])) - np.abs(_robust_z(F[0]))
    kp = int(np.argmax(nus))
    return dict(first=A[0], last=A[-1], kpeak=kp, nu=ndimage.gaussian_filter(nu_maps[kp], 1.0), X=X, Y=Yg, U=U, V=V, dps=dps, det=det,
                nus=np.array(nus), ps_steps=np.array(ps_steps), drift=drift)


def main():
    pick = pick_cases()
    rows = []
    fig, axs = plt.subplots(len(KINDS), 5, figsize=(11, 2.0 * len(KINDS)),
                            gridspec_kw=dict(width_ratios=[1, 1, 1.15, 1, 1.3]))
    heads = ["frame 0 (t = 0 s)", "frame 4 (t = 8 s),\nstage log removed", "where it changed beyond shot noise\n(Kalman surprise, largest step)",
             "drift the stage log does not show\n(rigid shift per frame, px)", "change per 2 s step\n(mean Kalman surprise)"]
    for i, (kind, label) in enumerate(KINDS):
        part, c, lab = pick[kind]
        d = np.load(part / c["file"])
        m = maps(d["frames"], d["stage_nm"], float(c["pixel_A"]))
        lo, hi = np.percentile(np.concatenate([m["first"].ravel(), m["last"].ravel()]), [1, 99])
        axs[i, 0].imshow(m["first"], cmap="gray", vmin=lo, vmax=hi)
        axs[i, 1].imshow(m["last"], cmap="gray", vmin=lo, vmax=hi)
        axs[i, 0].set_ylabel(f"{label}\n({c['specimen']}, {c['case']})", fontsize=8, rotation=0, ha="right", va="center")
        im = axs[i, 2].imshow(m["nu"], cmap="magma", vmin=0, vmax=max(4, np.percentile(m["nu"], 99.5)))
        cb = fig.colorbar(im, ax=axs[i, 2], fraction=0.046, pad=0.02); cb.ax.tick_params(labelsize=6)
        cb.set_label("nu^2 (1 = noise)", fontsize=6)
        k = m["kpeak"]
        axs[i, 2].text(2, 10, f"step {2*k}-{2*k+2} s", fontsize=6.5, color="white")
        for j in range(3):
            axs[i, j].set_xticks([]); axs[i, j].set_yticks([])
        ax = axs[i, 3]; dr = m["drift"]
        ax.plot(dr[:, 0], dr[:, 1], "-", color=GREY, lw=1)
        ax.scatter(dr[:, 0], dr[:, 1], c=np.arange(len(dr)), cmap="Blues", vmin=-2, vmax=4, edgecolor=NAVY, s=22, zorder=3)
        ax.set_xlim(-2.7, 2.7); ax.set_ylim(2.7, -2.7); ax.set_aspect("equal")
        ax.axhline(0, color=GREY, lw=0.5); ax.axvline(0, color=GREY, lw=0.5)
        ax.tick_params(labelsize=6); ax.set_xlabel("x (px)", fontsize=6, labelpad=1); ax.set_ylabel("y (px)", fontsize=6, labelpad=1)
        ax = axs[i, 4]; t = np.arange(1, 5)
        ax.bar(t, np.clip(m["nus"], 0, None), color=NAVY, width=0.6)
        for tt, v in zip(t, m["nus"]):
            ax.text(tt, max(v, 0), f"{v:.2f}" if abs(v) < 10 else f"{v:.0f}", ha="center", va="bottom", fontsize=6, color=NAVY)
        ax.set_ylim(0, max(0.3, 1.25 * max(m["nus"])))
        ax.set_xticks(t); ax.set_xticklabels([f"{2*k-2}-{2*k} s" for k in t], fontsize=6); ax.tick_params(axis="y", labelsize=6)
        ax.spines[["top", "right"]].set_visible(False)
        rows.append(dict(kind=kind, case=c["case"], specimen=c["specimen"], counts_per_px=c["counts_per_px"], onset=lab["onset"],
                         unlogged_drift_last_px=round(float(np.hypot(*m["drift"][-1])), 3),
                         kalman_steps="|".join(f"{q:.3f}" for q in m["nus"]), kalman_peak_step=k + 1,
                         spectrum_steps="|".join(f"{q:.4f}" for q in m["ps_steps"]),
                         detector_zrise_max=round(float(m["det"].max()), 2)))
    for j, h in enumerate(heads):
        axs[0, j].set_title(h, fontsize=8)
    fig.suptitle("What each cause looks like locally: the maps TRACE reduces to numbers (our own TEM-view simulations)",
                 fontsize=10, x=0.01, ha="left")
    fig.text(0.01, 0.004, "Source: scripts/local_maps.py on data/sim (scripts/simulate.py); one series per kind, the one with the most "
             "counts per pixel; 5 frames, 2 s apart; colour scale per row. results/local_maps_sim.csv", fontsize=6.5, color=GREY)
    fig.tight_layout(rect=(0.0, 0.012, 1, 0.975))
    Path("figures").mkdir(exist_ok=True)
    fig.savefig("figures/local_maps_sim.png", dpi=170); plt.close(fig)
    with open("results/local_maps_sim.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0])); w.writeheader(); w.writerows(rows)
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
