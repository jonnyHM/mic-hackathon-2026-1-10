"""Generate our own labelled training series with the kit's TEM-view simulator (headless).

    python -m scripts.simulate --n 300 --seed 1 --out data/sim/part1

Needs Node.js >= 20, the kit (scripts/get_data.sh clones it to /tmp/TEM-view-hackathon-2026) and TEM-view at the
kit's pinned commit (KIT/TEMVIEW_COMMIT), found through $TEMVIEW_ROOT. Generated data stay local (git-ignored):
the TEM-view license lets us use and publish our results, not redistribute the simulator's output as a dataset.

Our own recipe (the organisers' generator is not public), chosen from the kit README's class definitions:
- metadata (specimen, kV, pixel size, dose rate, counts per pixel) and stage steps are drawn from the kit's
  cases.csv rows and series of the same specimen (metadata and stage logs only, no labels);
- sample: the stage moves as logged (+ 0.02 nm readout noise); the specimen is reset to pristine before every
  frame, so the beam leaves no trace;
- instrument: as sample, plus one of: a focus step, an astigmatism step, drift the log does not show, a detector
  defect (hot pixels or a column of different gain) that stays in the frame, from a random frame on;
- beam: as sample but without the reset, and the dose rate raised 1-20x, so damage accumulates;
- specimen rules as in the kit README: UiO-66 ('mof') only beam; Au, Si, SrTiO3 never beam;
- defocus (and thickness for crystals and MOF) drawn at random per series, since the organisers' values
  are unknown;
- frames: 224 px simulated, binned 2x2 to 112 px, scaled to the counts per pixel, Poisson noise.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

KIT = Path(os.environ.get("KIT", "/tmp/TEM-view-hackathon-2026"))


def _patch_once(tk):
    """Apply the kit's TEM-view patch under a lock: several simulate processes started together would otherwise
    patch the same checkout at the same time and all but one fail."""
    import tempfile
    import time
    lock = Path(tempfile.gettempdir()) / "temview_kit_patch.lock"
    t0 = time.time()
    while True:
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            break
        except FileExistsError:
            if time.time() - t0 > 120:  # left behind by a killed process
                lock.unlink(missing_ok=True); t0 = time.time()
            time.sleep(0.2)
    try:
        tk.temview_root()  # applies the patch if it is not applied yet
    finally:
        os.close(fd); lock.unlink(missing_ok=True)


def connect():
    sys.path.insert(0, str(KIT / "kit"))
    import temview_kit as tk
    _patch_once(tk)
    return tk.connect()


def bin2(a):
    return a.reshape(a.shape[0] // 2, 2, a.shape[1] // 2, 2).mean((1, 3))


def kit_stats(data_dir):
    rows = list(csv.DictReader(open(Path(data_dir) / "cases.csv")))
    steps = {}
    for r in rows:
        s = np.load(Path(data_dir) / r["file"])["stage_nm"]
        steps.setdefault(r["specimen"], []).extend(list(np.diff(s, axis=0)))
    return rows, {k: np.array(v) for k, v in steps.items()}


ORIGINS_BY_SPEC = {"mof": ["beam"], "au": ["sample", "instrument"], "si": ["sample", "instrument"],
                   "sto": ["sample", "instrument"], "gr": ["sample", "instrument", "beam"],
                   "bio": ["sample", "instrument", "beam"]}


def one_series(tem, rng, meta, stage_steps, origin, n_frames=5, interval_steps=40, kinds=None, dose_max=20.0,
               noise_rng=None):
    # Poisson sampling uses a variable number of random draws that depends on the image; TEM-view images vary in
    # the last bits between runs, so the noise gets its own generator and the labels and stage log stay reproducible
    noise_rng = noise_rng if noise_rng is not None else rng
    spec, kV, pix = meta["specimen"], int(meta["kV"]), float(meta["pixel_A"])
    rate, counts = float(meta["dose_e_per_A2_per_s"]), float(meta["counts_per_px"])
    tem.set(mode="tem", specimen=spec, kV=kV, fov_nm=112 * pix / 10, realistic=False, dose=rate)
    # domain randomisation of imaging conditions (the organisers' values are unknown; settings persist between
    # calls, so every series sets them): defocus, and thickness for the crystals and the MOF
    params = {}
    if spec == "bio":
        params["defocus_nm"] = float(rng.uniform(-2500, -500))
    else:
        params["defocus_nm"] = float(rng.uniform(-60, 60))
    tem.set(defocus_nm=params["defocus_nm"])
    if spec in ("au", "si", "sto", "mof"):
        params["thickness_nm"] = float(rng.uniform(5, 60))
        tem.set(thickness_nm=params["thickness_nm"])
    tem.aberrations(A1=(0, 0))
    tem.fresh_specimen()
    df0 = tem.state()["defocus_nm"]
    info = dict(origin=origin, kind=origin, onset=-1)
    kind = origin
    if origin == "instrument":
        kind = rng.choice(kinds or ["focus", "astigmatism", "drift", "detector"])
        info["kind"] = str(kind); info["onset"] = int(rng.integers(1, n_frames))
    if origin == "beam":
        params["dose_factor"] = float(np.exp(rng.uniform(0, np.log(dose_max))))
        tem.set(dose=rate * params["dose_factor"])
        info["kind"] = "damage"; info["onset"] = 0
    big = spec == "bio"  # thick ice, large defocus: steps must be larger to matter
    drift_v = rng.uniform(0.05, 0.3) * rng.choice([-1, 1], 2) / np.sqrt(2)
    defect = None
    frames, log = [], [np.zeros(2)]
    for k in range(n_frames):
        if k > 0:
            mv = stage_steps[rng.integers(len(stage_steps))]
            extra = drift_v if (kind == "drift" and k >= info["onset"]) else 0.0
            tem.move(float(mv[0] + np.sum(extra * np.array([1, 0]))), float(mv[1] + np.sum(extra * np.array([0, 1]))))
            log.append(log[-1] + mv + rng.normal(0, 0.02, 2))
            tem.step(interval_steps)
        if origin != "beam":
            tem.fresh_specimen()
        if k == info["onset"] and kind == "focus":
            d = rng.uniform(150, 600) if big else rng.uniform(8, 40)
            params["focus_step_nm"] = float(rng.choice([-1, 1]) * d)
            tem.set(defocus_nm=float(df0 + params["focus_step_nm"]))
        if k == info["onset"] and kind == "astigmatism":
            m = rng.uniform(80, 400) if big else rng.uniform(4, 25)
            params["astig_nm"], params["astig_deg"] = float(m), float(rng.uniform(0, 180))
            tem.aberrations(A1=(params["astig_nm"], params["astig_deg"]))
        img = bin2(np.asarray(tem.acquire(steps=1).image, np.float64))
        if k == 0:
            scale = counts / img.mean()
        f = noise_rng.poisson(np.clip(img * scale, 0, None)).astype(np.float64)
        if kind == "detector" and k >= info["onset"]:
            if defect is None:
                if rng.random() < 0.5:
                    n = int(rng.integers(5, 40))
                    defect = ("hot", rng.integers(0, 112, (n, 2)), rng.uniform(3, 10, n))
                else:
                    defect = ("col", int(rng.integers(0, 112)), float(rng.choice([-1, 1]) * rng.uniform(0.3, 1.0)))
            if defect[0] == "hot":
                f[defect[1][:, 1], defect[1][:, 0]] *= defect[2]
            else:
                f[:, defect[1]] *= max(0.0, 1 + defect[2])
        frames.append(np.clip(f, 0, 65535).astype(np.uint16))
    if kind == "drift":
        params["drift_nm_per_frame"] = [float(v) for v in drift_v]
    if defect is not None:
        params["detector_defect"] = defect[0]
    info["params"] = params
    return np.stack(frames), np.array(log, np.float32), info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/kit")
    ap.add_argument("--out", default="data/sim/part1")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--origins", default="sample,instrument,beam", help="classes to generate, cycled in order")
    ap.add_argument("--specimens", default="", help="restrict to these kit specimens, e.g. gr,bio (default: all)")
    ap.add_argument("--kinds", default="focus,astigmatism,drift,detector", help="instrument changes to draw from")
    ap.add_argument("--dose-max", type=float, default=20.0, help="beam cases: dose rate x U_log(1, dose-max)")
    ap.add_argument("--frames", type=int, default=5)
    a = ap.parse_args()
    origins = a.origins.split(","); kinds = a.kinds.split(",")
    only = set(a.specimens.split(",")) if a.specimens else None
    rng = np.random.default_rng(a.seed)
    rows, steps = kit_stats(a.data)
    out = Path(a.out); (out / "series").mkdir(parents=True, exist_ok=True)
    tem = connect()
    cases = []
    for i in range(a.n):
        origin = origins[i % len(origins)]
        specs = [s for s, o in ORIGINS_BY_SPEC.items() if origin in o and (only is None or s in only)]
        if not specs:
            raise SystemExit(f"no specimen in {sorted(only)} can show origin '{origin}' (kit rules)")
        meta = dict(rows[rng.choice([j for j, r in enumerate(rows) if r["specimen"] in specs])])
        F, log, info = one_series(tem, rng, meta, steps[meta["specimen"]], origin, n_frames=a.frames, kinds=kinds,
                                  dose_max=a.dose_max, noise_rng=np.random.default_rng([a.seed, i]))
        name = f"sim{a.seed}-{i:04d}"
        np.savez_compressed(out / "series" / f"{name}.npz", frames=F, stage_nm=log)
        cases.append(dict(case=name, split="dev", file=f"series/{name}.npz", specimen=meta["specimen"], kV=meta["kV"],
                          pixel_A=meta["pixel_A"], frame_interval_s=2.0, dose_e_per_A2_per_s=meta["dose_e_per_A2_per_s"],
                          counts_per_px=meta["counts_per_px"], origin=origin, kind=info["kind"], onset=info["onset"],
                          params=info["params"]))
        if i % 25 == 0:
            print(i, name, meta["specimen"], info, flush=True)
    keys = list(cases[0])
    with open(out / "cases.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, keys[:9]); w.writeheader(); w.writerows([{k: c[k] for k in keys[:9]} for c in cases])
    with open(out / "dev_labels.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["case", "origin", "kind", "onset"])
        for c in cases:
            w.writerow([c["case"], c["origin"], c["kind"], c["onset"]])
    with open(out / "params.jsonl", "w") as fh:  # per-series ground truth of the imaging conditions and the change
        for c in cases:
            fh.write(json.dumps(dict(case=c["case"], specimen=c["specimen"], origin=c["origin"], kind=c["kind"],
                                     onset=c["onset"], **c["params"])) + "\n")
    (out / "recipe.json").write_text(json.dumps(dict(vars(a), temview_commit=os.environ.get("TEMVIEW_COMMIT", "")), indent=1))


if __name__ == "__main__":
    main()
