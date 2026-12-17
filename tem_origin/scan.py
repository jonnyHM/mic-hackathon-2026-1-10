"""Row-wise scan offsets."""
from __future__ import annotations

import numpy as np


def scan_row_offsets(U, min_valid=8):
    """Row-wise scan distortion estimate for an SEM raster (fast scan along x, rows acquired in sequence).

    A beam/stage drift during the raster shifts each image row as a whole, so it adds a function d(y) to the
    measured displacement that is constant along every row. Material fields are not constant along rows, so
    d is estimated from the median (over x) of the difference between adjacent node rows, summed over rows.
    The linear part of d is removed: a constant or linear-in-y term is indistinguishable from rigid motion and
    rotation of the specimen, which are real and are kept. Returns d with the shape of the node rows (n_rows,).
    """
    diff = np.diff(U, axis=0)
    ok = np.isfinite(diff).sum(1) >= min_valid
    step = np.where(ok, np.nanmedian(np.where(np.isfinite(diff), diff, np.nan), axis=1), 0.0)
    d = np.concatenate([[0.0], np.cumsum(step)])
    y = np.arange(d.size, dtype=float)
    A = np.stack([np.ones_like(y), y], 1)
    coef, *_ = np.linalg.lstsq(A, d, rcond=None)
    return d - A @ coef
