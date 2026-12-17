"""Compute and cache the feature groups for every series of a data folder (cases.csv + series/), in parallel.

    python -m scripts.cache_features data/sim/part1 [--workers 4] [--frames 5]

Writes <folder>/features_n<frames>.pkl in the same format as scripts/evaluate.py.
"""
from __future__ import annotations

import argparse
import pickle
import time
import warnings
from multiprocessing import Pool
from pathlib import Path

from tem_origin.features import GROUPS, case_features, load_cases, load_series

warnings.filterwarnings("ignore")


def _one(args):
    warnings.filterwarnings("ignore")
    folder, case, frames = args
    F, s = load_series(folder, case)
    return case_features(F, s, float(case["pixel_A"]), list(GROUPS), n_frames=frames)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--frames", type=int, default=None)
    a = ap.parse_args()
    cases = load_cases(a.folder)
    t0 = time.perf_counter()
    with Pool(a.workers) as p:
        feats = p.map(_one, [(a.folder, c, a.frames) for c in cases], chunksize=4)
    out = Path(a.folder) / f"features_n{a.frames or 5}.pkl"
    out.write_bytes(pickle.dumps((feats, {})))
    print(f"{len(cases)} series, {time.perf_counter() - t0:.0f} s -> {out}")


if __name__ == "__main__":
    main()
