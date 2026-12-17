"""Classical subset DIC: integer-pixel ZNCC search + first-order (affine) IC-GN with bicubic B-spline
interpolation (Pan et al., Exp. Mech. 2013, doi 10.1007/s11340-013-9717-6). Vectorised over subsets so the
same engine serves full DIC and the adaptive method; cost is reported as subsets x iterations as well as ms.

Shape-function parameters per subset: p = (u, ux, uy, v, vx, vy); a reference point (x, y) at offset
(dx, dy) from the subset centre maps to x + u + ux*dx + uy*dy, y + v + vx*dx + vy*dy.
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage


class Reference:
    """Precomputes everything that depends only on the reference image and a subset half-width M."""

    def __init__(self, ref: np.ndarray):
        self.f = ref.astype(np.float64)
        # 4th-order central differences for the reference gradients
        F = self.f
        self.gx = np.zeros_like(F); self.gy = np.zeros_like(F)
        self.gx[:, 2:-2] = (F[:, :-4] - 8 * F[:, 1:-3] + 8 * F[:, 3:-1] - F[:, 4:]) / 12
        self.gy[2:-2, :] = (F[:-4, :] - 8 * F[1:-3, :] + 8 * F[3:-1, :] - F[4:, :]) / 12
        self._cache = {}

    def precompute(self, centres: np.ndarray, M: int):
        """Cache template data for a fixed node set (reference-only work, done once per test). Skipped when
        it would not fit in memory (then the data are computed per call)."""
        self._grid = getattr(self, "_grid", {})
        if len(centres) * (2 * M + 1) ** 2 > 3 * MAX_PIX:
            return
        self._grid[M] = (centres.copy(), self.subset_data(centres, M))

    def lookup(self, ids: np.ndarray, M: int):
        centres, S = self._grid[M]
        out = {k: (v[ids] if isinstance(v, np.ndarray) and v.ndim >= 2 and k not in ("dx", "dy") else v)
               for k, v in S.items()}
        return out

    def subset_data(self, centres: np.ndarray, M: int):
        """Template values, steepest-descent images and inverse Hessians for subsets at integer centres."""
        key = M
        if key not in self._cache:
            d = np.arange(-M, M + 1)
            dy, dx = np.meshgrid(d, d, indexing="ij")
            self._cache[key] = (dx.ravel().astype(float), dy.ravel().astype(float))
        dx, dy = self._cache[key]
        cx, cy = centres[:, 0:1], centres[:, 1:2]
        xs, ys = cx + dx[None], cy + dy[None]  # (N, P)
        f = self.f[ys.astype(int), xs.astype(int)]
        fx = self.gx[ys.astype(int), xs.astype(int)]
        fy = self.gy[ys.astype(int), xs.astype(int)]
        fm = f.mean(1, keepdims=True)
        df = np.sqrt(((f - fm) ** 2).sum(1, keepdims=True))
        SD = np.stack([fx, fx * dx, fx * dy, fy, fy * dx, fy * dy], -1)  # (N, P, 6)
        Hs = np.einsum("npi,npj->nij", SD, SD)
        Hinv = np.linalg.inv(Hs)
        return dict(dx=dx, dy=dy, f=f, fm=fm, df=df, SD=SD, Hinv=Hinv, cx=cx, cy=cy)


def _warp_mats(p):
    u, ux, uy, v, vx, vy = p.T
    A = np.zeros((len(p), 3, 3))
    A[:, 0, 0] = 1 + ux; A[:, 0, 1] = uy; A[:, 0, 2] = u
    A[:, 1, 0] = vx; A[:, 1, 1] = 1 + vy; A[:, 1, 2] = v
    A[:, 2, 2] = 1
    return A


def _params(A):
    return np.stack([A[:, 0, 2], A[:, 0, 0] - 1, A[:, 0, 1], A[:, 1, 2], A[:, 1, 0], A[:, 1, 1] - 1], 1)


MAX_PIX = 4_000_000  # subsets x pixels per batch (bounds memory on large images)


def icgn(refobj: Reference, gcoef: np.ndarray, centres: np.ndarray, p0: np.ndarray, M: int,
         max_iter=30, tol=1e-3, ids=None):
    """Batched IC-GN, split into chunks of at most MAX_PIX subset pixels."""
    N, P = len(centres), (2 * M + 1) ** 2
    if N * P <= MAX_PIX:
        return _icgn(refobj, gcoef, centres, p0, M, max_iter, tol, ids)
    k = max(1, MAX_PIX // P)
    parts = [_icgn(refobj, gcoef, centres[i:i + k], p0[i:i + k], M, max_iter, tol,
                   None if ids is None else np.asarray(ids)[i:i + k]) for i in range(0, N, k)]
    return tuple(np.concatenate([q[j] for q in parts]) for j in range(4))


def _icgn(refobj: Reference, gcoef: np.ndarray, centres: np.ndarray, p0: np.ndarray, M: int,
          max_iter=30, tol=1e-3, ids=None):
    """Batched IC-GN. centres (N, 2) integer (x, y); p0 (N, 6) initial guess.
    Returns p (N, 6), zncc (N,), iterations used per subset (N,), converged (N,)."""
    N = len(centres)
    if N == 0:
        return np.zeros((0, 6)), np.zeros(0), np.zeros(0, int), np.zeros(0, bool)
    if ids is not None and M in getattr(refobj, "_grid", {}):
        S = refobj._grid[M][1]
        sel = np.asarray(ids)
    else:
        S = refobj.subset_data(centres, M)
        sel = np.arange(N)
    dx, dy = S["dx"], S["dy"]
    p = p0.astype(float).copy()
    its = np.zeros(N, int)
    conv = np.zeros(N, bool)
    active = np.arange(N)
    H, W = gcoef.shape
    for _ in range(max_iter):
        if len(active) == 0:
            break
        pa = p[active]
        xs = S["cx"][sel[active]] + dx[None] + pa[:, 0:1] + pa[:, 1:2] * dx[None] + pa[:, 2:3] * dy[None]
        ys = S["cy"][sel[active]] + dy[None] + pa[:, 3:4] + pa[:, 4:5] * dx[None] + pa[:, 5:6] * dy[None]
        g = ndimage.map_coordinates(gcoef, [ys, xs], order=3, prefilter=False, mode="nearest")
        gm = g.mean(1, keepdims=True)
        dg = np.sqrt(((g - gm) ** 2).sum(1, keepdims=True)) + 1e-12
        f, fm, df = S["f"][sel[active]], S["fm"][sel[active]], S["df"][sel[active]]
        r = (f - fm) - df / dg * (g - gm)  # (n, P)
        b = np.einsum("npi,np->ni", S["SD"][sel[active]], r)
        dp = -np.einsum("nij,nj->ni", S["Hinv"][sel[active]], b)
        A = _warp_mats(pa) @ np.linalg.inv(_warp_mats(dp))
        p[active] = _params(A)
        its[active] += 1
        step = np.sqrt(dp[:, 0] ** 2 + dp[:, 3] ** 2 + (M * dp[:, [1, 2, 4, 5]]) ** 2 @ np.ones(4))
        done = step < tol
        conv[active[done]] = True
        bad = ~np.isfinite(p[active]).all(1) | (np.abs(p[active][:, [0, 3]]) > 1e3).any(1)
        p[active[bad]] = p0[active[bad]]
        active = active[~done & ~bad]
    # final ZNCC
    xs = S["cx"][sel] + dx[None] + p[:, 0:1] + p[:, 1:2] * dx[None] + p[:, 2:3] * dy[None]
    ys = S["cy"][sel] + dy[None] + p[:, 3:4] + p[:, 4:5] * dx[None] + p[:, 5:6] * dy[None]
    g = ndimage.map_coordinates(gcoef, [ys, xs], order=3, prefilter=False, mode="nearest")
    gz = g - g.mean(1, keepdims=True)
    fz = S["f"][sel] - S["fm"][sel]
    zncc = (gz * fz).sum(1) / (np.sqrt((gz ** 2).sum(1) * (fz ** 2).sum(1)) + 1e-12)
    return p, zncc, its, conv


def integer_search(ref: np.ndarray, cur: np.ndarray, centres: np.ndarray, M: int, guess: np.ndarray,
                   radius: int = 8):
    """Integer-pixel ZNCC search (cv2.matchTemplate, TM_CCOEFF_NORMED) in a window of +-radius px around
    `guess` (N, 2). Returns integer displacements (N, 2) and peak ZNCC (N,)."""
    ref32 = ref.astype(np.float32)
    cur32 = cur.astype(np.float32)
    H, W = cur.shape
    out = np.zeros((len(centres), 2))
    peak = np.zeros(len(centres))
    for i, ((cx, cy), (gx, gy)) in enumerate(zip(centres, np.round(guess).astype(int))):
        tpl = ref32[cy - M:cy + M + 1, cx - M:cx + M + 1]
        x0, y0 = cx + gx - M - radius, cy + gy - M - radius
        x1, y1 = cx + gx + M + radius + 1, cy + gy + M + radius + 1
        x0c, y0c, x1c, y1c = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
        win = cur32[y0c:y1c, x0c:x1c]
        if win.shape[0] < tpl.shape[0] or win.shape[1] < tpl.shape[1]:
            out[i] = guess[i]; continue
        res = cv2.matchTemplate(win, tpl, cv2.TM_CCOEFF_NORMED)
        _, mx, _, loc = cv2.minMaxLoc(res)
        out[i] = (x0c + loc[0] + M - cx, y0c + loc[1] + M - cy)
        peak[i] = mx
    return out, peak


def global_shift(a: np.ndarray, b: np.ndarray):
    """Rigid sub-pixel shift of b relative to a by phase correlation (cv2.phaseCorrelate)."""
    win = cv2.createHanningWindow(a.shape[::-1], cv2.CV_64F)
    (sx, sy), _ = cv2.phaseCorrelate(a.astype(np.float64), b.astype(np.float64), win)
    return np.array([sx, sy])


def prepare_current(cur: np.ndarray):
    return ndimage.spline_filter(cur.astype(np.float64), order=3)
