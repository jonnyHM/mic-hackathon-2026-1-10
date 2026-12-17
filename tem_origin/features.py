"""Challenge 1.10 (TEM-view kit, challenge 5): did a change in a short TEM series come from the specimen
('sample'), the microscope or detector ('instrument'), or beam damage ('beam')?

Image-matching techniques (IC-GN, ZNCC, DIS, PIV, Fourier-Mellin, dot tracking, edges, CLAHE, GP field
smoothness, row-wise offsets, a small displacement network, CUSUM-style step-vs-ramp) and change-over-time techniques
(per-pixel Kalman temporal prior with Poisson noise, split-conformal prediction sets). Every technique is one feature group, so
the evaluation script can switch groups on and off (ablation).

Physics used:
- The stage log says where the specimen should be: image shift of frame k = -(stage_k - stage_0) / pixel size
  (checked on the dev cases: phase correlation agrees with this sign). The log has ~0.02 nm error, so a
  residual shift is scored in units of 0.2 A / pixel_A pixels.
- Frames are Poisson counts. After registration, (a - b) / sqrt(a + b) has variance 1 when nothing but the stage
  moved (Fourier shifting keeps white-noise variance). Excess over 1 = real change.
- A knob (focus/astigmatism step, gain step) changes things once; dose keeps changing them (the kit's own rule,
  which the CUSUM step-vs-ramp features measure).
- The power spectrum does not depend on where the specimen is, so it separates optics changes (focus,
  astigmatism) and loss of crystalline order (beam) from stage moves.
- Detector defects stay in detector coordinates; the specimen moves with the stage.
"""
from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage

from .icgn import Reference, icgn, prepare_current

ORIGINS = ("sample", "instrument", "beam")
CONTESTED = ("gr", "bio")
STAGE_ERR_A = 0.2  # logged stage error ~0.02 nm (kit README)


# ------------------------------------------------------------------------------------------------ data
def load_cases(data_dir):
    data_dir = Path(data_dir)
    with open(data_dir / "cases.csv") as f:
        cases = list(csv.DictReader(f))
    labels = {}
    p = data_dir / "dev_labels.csv"
    if p.exists():
        with open(p) as f:
            labels = {r["case"]: r["origin"] for r in csv.DictReader(f)}
    for c in cases:
        c["origin"] = labels.get(c["case"])
    return cases


def load_series(data_dir, case):
    d = np.load(Path(data_dir) / case["file"])
    return d["frames"].astype(np.float64), d["stage_nm"].astype(np.float64)


# ------------------------------------------------------------------------------------------------ scoring
def macro_f1(pairs):
    """100 x macro-F1 over the three origins (same definition as the kit's score_origin.py)."""
    f = []
    for o in ORIGINS:
        tp = sum(t == o and p == o for t, p in pairs)
        fp = sum(t != o and p == o for t, p in pairs)
        fn = sum(t == o and p != o for t, p in pairs)
        f.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return 100 * sum(f) / len(f)


def score(truth, pred, specimen):
    """truth, pred, specimen: lists. Final = mean of all-case and contested-case (gr, bio) macro-F1."""
    pairs = list(zip(truth, pred))
    hard = [(t, p) for t, p, s in zip(truth, pred, specimen) if s in CONTESTED]
    a, b = macro_f1(pairs), macro_f1(hard)
    return dict(all=round(a, 1), contested=round(b, 1), final=round((a + b) / 2, 1))


# ------------------------------------------------------------------------------------------------ helpers
def fshift(a, dx, dy):
    """a moved by (dx, dy) px with a Fourier phase ramp (sub-pixel, keeps white-noise variance)."""
    ky, kx = np.meshgrid(np.fft.fftfreq(a.shape[0]), np.fft.fftfreq(a.shape[1]), indexing="ij")
    return np.fft.ifft2(np.fft.fft2(a) * np.exp(-2j * np.pi * (kx * dx + ky * dy))).real


def expected_shift(stage_nm, pixel_A):
    """Image displacement (x, y) of each frame relative to frame 0 implied by the stage log, in px."""
    px = stage_nm * 10.0 / pixel_A
    return -(px - px[0])


def align_all(F, e):
    """All frames moved back onto frame 0 by the stage-log shift, cropped to the region all frames share."""
    al = np.stack([fshift(f, -ex, -ey) for f, (ex, ey) in zip(F, e)])
    t = int(np.ceil(np.abs(e).max())) + 4
    t = min(t, 40)
    return al[:, t:-t, t:-t], t


def refine(F, e, max_px=2.5):
    """Rigid sub-pixel correction of the stage-log shift: phase correlation of each frame against frame 0 after
    the logged shift, kept only within +-max_px (a lattice repeats, so larger answers are aliases). Returns the
    corrected shifts and the corrections (the drift the log does not show)."""
    A, t = align_all(F, e)
    win = cv2.createHanningWindow(A.shape[1:][::-1], cv2.CV_64F)
    d = np.zeros_like(e)
    for k in range(1, len(F)):
        (dx, dy), _ = cv2.phaseCorrelate(A[0], A[k], win)
        if np.hypot(dx, dy) <= max_px:
            d[k] = (dx, dy)
    # IC-GN, one large subset, from the phase-correlation answer: sub-0.05 px rigid shift
    A, t = align_all(F, e + d)
    n = A.shape[1]
    M = (n - 1) // 2 - 4
    a0 = ndimage.gaussian_filter(A[0], 0.7)
    R = Reference(a0)
    c = np.array([[n // 2, n // 2]])
    for k in range(1, len(F)):
        p, z, _, conv = icgn(R, prepare_current(ndimage.gaussian_filter(A[k], 0.7)), c, np.zeros((1, 6)), M, max_iter=50)
        if conv[0] and np.hypot(p[0, 0], p[0, 3]) < 1.5:
            d[k] += (p[0, 0], p[0, 3])
    return e + d, d


def zncc(a, b):
    a = a - a.mean(); b = b - b.mean()
    return float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-12))


def u8(a):
    lo, hi = np.percentile(a, [0.5, 99.5])
    return np.clip((a - lo) / (hi - lo + 1e-9) * 255, 0, 255).astype(np.uint8)


def step_ramp(c):
    """Step-vs-ramp summary of a per-step change series c (>= 0 means change): total, share of the largest
    step (1 = one jump), number of steps above 25 % of the largest, CUSUM onset (first step whose cumulative
    sum exceeds half the total; -1 if no change), and slope of the cumulative change."""
    c = np.clip(np.asarray(c, float), 0, None)
    tot = c.sum()
    if tot <= 1e-9:
        return [0.0, 0.0, 0.0, -1.0, 0.0]
    cs = np.cumsum(c)
    onset = float(np.argmax(cs >= 0.5 * tot))
    slope = float(np.polyfit(np.arange(len(cs)), cs, 1)[0]) if len(cs) > 1 else 0.0
    return [float(tot), float(c.max() / tot), float((c > 0.25 * c.max()).sum()), onset, slope]


# ------------------------------------------------------------------------------------------------ feature groups
def g_drift(F, A, ctx):
    """Rigid correction to the stage log found by phase correlation, in stage-error units (0.2 A): size, trend
    (steady drift) and how much it improves the Poisson match (chi2 with log only vs log + correction)."""
    pxerr = STAGE_ERR_A / ctx["pixel_A"]
    d = np.hypot(*ctx["drift"].T)[1:] / pxerr
    gain = 0.0
    if "chi_cons" in ctx and "chi_cons_log" in ctx:
        gain = float(np.median(ctx["chi_cons_log"]) - np.median(ctx["chi_cons"]))
    return dict(dr_max=float(d.max()), dr_last=float(d[-1]), dr_trend=float(np.polyfit(np.arange(len(d)), d, 1)[0]),
                dr_gain=gain)


def g_intensity(F, A, ctx):
    """Mean counts per frame relative to frame 0 (gain or dose-rate steps)."""
    m = F.mean((1, 2)) / F[0].mean()
    d = np.abs(np.diff(m))
    return dict(int_range=float(m.max() - m.min()), int_maxstep=float(d.max()),
                int_stepshare=float(d.max() / (d.sum() + 1e-9)))


def g_poisson(F, A, ctx):
    """Noise-normalised change between registered frames: chi2 = mean(((a - s*b) / sqrt(a + s*b))^2), s
    matches the mean counts. 1 = only Poisson noise. Consecutive and to-first."""
    sig = ctx.get("chi_sigma", 1.0)
    delta = np.zeros((21, 21)); delta[10, 10] = 1
    kfac = float((ndimage.gaussian_filter(delta, sig) ** 2).sum())  # variance factor of the smoothing

    def chi(a, b):
        s = a.mean() / b.mean()
        d = ndimage.gaussian_filter(a - s * b, sig) / np.sqrt(kfac * np.clip(ndimage.gaussian_filter(a + s * s * b, sig), 1, None))
        return float((d[3:-3, 3:-3] ** 2).mean())
    cons = [chi(A[k - 1], A[k]) - 1 for k in range(1, len(A))]
    first = [chi(A[0], A[k]) - 1 for k in range(1, len(A))]
    L = ctx["A_log"]
    ctx["chi_cons_log"] = [chi(L[k - 1], L[k]) - 1 for k in range(1, len(L))]
    ctx["chi_cons"] = cons
    out = dict(chi_first_last=first[-1], chi_cons_max=max(cons), chi_cons_med=float(np.median(cons)))
    return out


def g_cusum(F, A, ctx):
    """Step vs ramp (CUSUM) on the consecutive noise-normalised change series."""
    if "chi_cons" not in ctx:
        g_poisson(F, A, ctx)
    s = step_ramp(ctx["chi_cons"])
    m = np.array(ctx["chi_cons"])
    return dict(cus_total=s[0], cus_share=s[1], cus_nsteps=s[2], cus_onset=s[3], cus_slope=s[4],
                cus_last_over_max=float(max(m[-1], 0) / (max(m.max(), 1e-9))))


def g_zncc(F, A, ctx):
    """Whole-image ZNCC of registered frames, relative to what noise allows (baseline-like 'match')."""
    match = np.array([zncc(A[0], A[k]) for k in range(1, len(A))])
    step = np.array([zncc(A[k - 1], A[k]) for k in range(1, len(A))])
    m = np.r_[1.0, match / max(np.median(step), 0.05)]
    drops = -np.diff(np.minimum.accumulate(m))
    return dict(z_match_last=float(match[-1]), z_step_min=float(step.min()), z_drop_total=float(drops.sum()),
                z_drop_share=float(drops.max() / (drops.sum() + 1e-9)))


def _icgn_pair(a, b, M=8, step=8, margin=10):
    H, W = a.shape
    xs = np.arange(margin, W - margin, step); ys = np.arange(margin, H - margin, step)
    X, Y = np.meshgrid(xs, ys)
    c = np.stack([X.ravel(), Y.ravel()], 1).astype(int)
    R = Reference(a)
    p, z, _, conv = icgn(R, prepare_current(b), c, np.zeros((len(c), 6)), M, max_iter=40)
    return p, z, conv, X, Y


def g_icgn(F, A, ctx):
    """IC-GN residual field (after the stage-log shift) frame 0 -> k and k-1 -> k on an 8 px grid:
    rigid residual in stage-error units, spatial spread, non-affine part, affine scale/rotation, subset ZNCC."""
    pxerr = STAGE_ERR_A / ctx["pixel_A"]
    out = {}
    res, spread, nonaff, scale, rot, zm, zlo, zsd = [], [], [], [], [], [], [], []
    for k in range(1, len(A)):
        a = A[0] / A[0].mean(); b = A[k] / A[k].mean()
        a = ndimage.gaussian_filter(a, 0.7); b = ndimage.gaussian_filter(b, 0.7)
        p, z, conv, X, Y = _icgn_pair(a, b)
        ok = np.isfinite(p).all(1) & (np.abs(p[:, [0, 3]]) < 6).all(1)
        if ok.sum() < 6:
            ok[:] = True
        U, V = p[ok, 0], p[ok, 3]
        x, y = X.ravel()[ok].astype(float), Y.ravel()[ok].astype(float)
        G = np.stack([np.ones_like(x), x - x.mean(), y - y.mean()], 1)
        cu, *_ = np.linalg.lstsq(G, U, rcond=None); cv_, *_ = np.linalg.lstsq(G, V, rcond=None)
        res.append(np.hypot(np.median(U), np.median(V)) / pxerr)
        spread.append(float(np.hypot(*[1.4826 * np.median(np.abs(q - np.median(q))) for q in (U, V)])))
        nonaff.append(float(np.sqrt(np.mean((U - G @ cu) ** 2 + (V - G @ cv_) ** 2))))
        scale.append(float(0.5 * (cu[1] + cv_[2]))); rot.append(float(0.5 * (cv_[1] - cu[2])))
        zm.append(float(np.mean(z[ok]))); zlo.append(float(np.percentile(z[ok], 10))); zsd.append(float(np.std(z[ok])))
    ctx["icgn_res"] = res
    r = np.array(res)
    out.update(ic_res_max=float(r.max()), ic_res_trend=float(np.polyfit(np.arange(len(r)), r, 1)[0]),
               ic_spread=float(max(spread)), ic_nonaff=float(max(nonaff)), ic_scale=float(np.abs(scale).max()),
               ic_rot=float(np.abs(rot).max()), ic_z_last=zm[-1], ic_z_drop=zm[0] - zm[-1], ic_zlo=min(zlo),
               ic_zsd=max(zsd))
    return out


def g_dis(F, A, ctx):
    """DIS optical flow on the registered frames: residual rigid shift and flow spread."""
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    pxerr = STAGE_ERR_A / ctx["pixel_A"]
    med, sd = [], []
    a8 = u8(ndimage.gaussian_filter(A[0], 1.0))
    for k in range(1, len(A)):
        fl = dis.calc(a8, u8(ndimage.gaussian_filter(A[k], 1.0)), None)[6:-6, 6:-6].reshape(-1, 2)
        med.append(np.hypot(*np.median(fl, 0)) / pxerr)
        sd.append(float(np.hypot(*fl.std(0))))
    return dict(dis_res_max=float(max(med)), dis_spread=float(max(sd)))


def g_piv(F, A, ctx):
    """OpenPIV cross-correlation on the registered frames: vector spread and signal-to-noise."""
    from openpiv import pyprocess as pp
    n = A.shape[1]
    w = 24 if n >= 56 else 16
    sd, s2 = [], []
    for k in range(1, len(A)):
        try:
            u, v, s2n = pp.extended_search_area_piv(A[0].astype(np.float64), A[k].astype(np.float64), window_size=w,
                                                    overlap=w // 2, search_area_size=w,
                                                    sig2noise_method="peak2peak", subpixel_method="gaussian")
            sd.append(float(np.hypot(np.nanstd(u), np.nanstd(v)))); s2.append(float(np.nanmedian(s2n)))
        except Exception:
            sd.append(0.0); s2.append(0.0)
    return dict(piv_spread=float(max(sd)), piv_s2n_min=float(min(s2)))


def _ps(a):
    a = a / a.mean()
    w = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
    P = np.abs(np.fft.fftshift(np.fft.fft2((a - a.mean()) * w))) ** 2
    return P


def g_fft(F, A, ctx):
    """Power spectrum (shift invariant): band ratios (focus), ellipticity (astigmatism), spectrum correlation
    and lattice-peak strength over time (crystalline order lost to the beam). Uses unregistered full frames."""
    n = F.shape[1]
    ky, kx = np.meshgrid(np.arange(n) - n // 2, np.arange(n) - n // 2, indexing="ij")
    r = np.hypot(kx, ky) / (n / 2)
    Ps = [_ps(f) for f in F]
    # noise floor = Poisson white noise, estimated in the corners (r > 0.95)
    feats = []
    for P in Ps:
        floor = np.median(P[r > 0.95])
        S = np.clip(P - floor, 0, None)
        lo = S[(r > 0.05) & (r < 0.25)].sum(); mid = S[(r >= 0.25) & (r < 0.5)].sum(); hi = S[(r >= 0.5) & (r < 0.9)].sum()
        m = (r > 0.05) & (r < 0.9)
        wgt = S[m]; X = np.stack([kx[m], ky[m]], 1).astype(float)
        C = (X * wgt[:, None]).T @ X / (wgt.sum() + 1e-12)
        ev = np.linalg.eigvalsh(C)
        peak = np.percentile(P[m], 99.9) / (np.median(P[m]) + 1e-12)
        feats.append([mid / (lo + 1e-12), hi / (lo + 1e-12), ev[1] / (ev[0] + 1e-12), np.log(peak)])
    feats = np.array(feats)
    lp = [np.log(P[(r > 0.05) & (r < 0.9)] + 1e-9) for P in Ps]
    pc_cons = [1 - zncc(lp[k - 1], lp[k]) for k in range(1, len(lp))]
    ctx["ps_cons"] = pc_cons
    d = np.abs(np.diff(feats, axis=0))
    s = step_ramp(pc_cons)
    return dict(ps_band_mid=float(np.ptp(feats[:, 0]) / (feats[:, 0].mean() + 1e-9)),
                ps_band_hi=float(np.ptp(feats[:, 1]) / (feats[:, 1].mean() + 1e-9)),
                ps_ellip=float(np.ptp(feats[:, 2])), ps_ellip_step=float(d[:, 2].max() / (d[:, 2].sum() + 1e-9)),
                ps_peak_drop=float(feats[0, 3] - feats[-1, 3]), ps_change=s[0], ps_change_share=s[1])


def g_fmellin(F, A, ctx):
    """Fourier-Mellin: scale and rotation between frame 0 and k from the log-polar magnitude spectrum."""
    n = F.shape[1]
    c = (n / 2, n / 2)
    def lp(a):
        P = np.sqrt(_ps(a)).astype(np.float32)
        return cv2.warpPolar(P, (n, n), c, n / 2, cv2.WARP_POLAR_LOG + cv2.INTER_LINEAR)
    L0 = lp(F[0])
    sc, ro, resp = [], [], []
    for k in range(1, len(F)):
        (dx, dy), rr = cv2.phaseCorrelate(L0.astype(np.float64), lp(F[k]).astype(np.float64))
        sc.append(abs(np.exp(dx * np.log(n / 2) / n) - 1)); ro.append(abs(dy * 360.0 / n)); resp.append(rr)
    return dict(fm_scale=float(max(sc)), fm_rot=float(max(ro)), fm_resp_min=float(min(resp)))


def _dots(a, sigma):
    g = ndimage.gaussian_filter(a, sigma)
    mx = ndimage.maximum_filter(g, size=int(3 * sigma) | 1)
    thr = g.mean() + 0.5 * g.std()
    y, x = np.nonzero((g == mx) & (g > thr))
    return np.stack([x, y], 1).astype(float)


def g_dots(F, A, ctx):
    """Dot (blob) tracking: share of bright blobs in frame k with a partner within
    1.5 px in frame k-1 after registration, and change in blob count."""
    sigma = max(1.0, 0.6 / ctx["pixel_A"] * 1.0)
    from scipy.spatial import cKDTree
    pts = [_dots(a, sigma) for a in A]
    kept = []
    for k in range(1, len(pts)):
        if len(pts[k]) == 0 or len(pts[k - 1]) == 0:
            kept.append(0.0); continue
        d, _ = cKDTree(pts[k - 1]).query(pts[k])
        kept.append(float((d < 1.5).mean()))
    cnt = np.array([len(p) for p in pts], float)
    return dict(dot_kept_min=float(min(kept)), dot_kept_drop=float(kept[0] - kept[-1]),
                dot_count_change=float((cnt[-1] - cnt[0]) / (cnt[0] + 1)))


def g_edges(F, A, ctx):
    """Canny edge density per registered frame (smoothed): relative change first -> last and largest step."""
    dens = []
    for a in A:
        e = cv2.Canny(u8(ndimage.gaussian_filter(a, 1.5)), 50, 150)
        dens.append(e.mean() / 255)
    dens = np.array(dens)
    d = np.abs(np.diff(dens))
    return dict(edge_change=float((dens[-1] - dens[0]) / (dens[0] + 1e-6)), edge_step_share=float(d.max() / (d.sum() + 1e-9)))


def g_clahe(F, A, ctx):
    """CLAHE contrast enhancement then ZNCC of registered frames."""
    cl = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
    B = [cl.apply(u8(ndimage.gaussian_filter(a, 1.0))).astype(float) for a in A]
    step = [zncc(B[k - 1], B[k]) for k in range(1, len(B))]
    return dict(clahe_match_last=zncc(B[0], B[-1]), clahe_step_min=float(min(step)))


def _robust_z(x):
    m = np.median(x)
    return (x - m) / (1.4826 * np.median(np.abs(x - m)) + 1e-9)


def g_detector(F, A, ctx):
    """Detector defects appear in detector coordinates at some frame and stay: rise (vs frame 0) of the largest
    robust pixel z-score, of the count of |z| > 12 pixels, and of the largest column / row-mean z-score. A rise,
    not the level, is used because lattice rows parallel to the detector columns give large column z-scores in
    every frame (seen on SrTiO3 'sample' cases)."""
    zmax, n12, col, row = [], [], [], []
    for f in F:
        z = _robust_z(f)
        zmax.append(float(z.max())); n12.append(float((np.abs(z) > 12).sum()))
        col.append(float(np.abs(_robust_z(f.mean(0))).max())); row.append(float(np.abs(_robust_z(f.mean(1))).max()))
    rise = lambda v: float(max(v[1:]) - v[0])
    return dict(det_zmax_rise=rise(zmax), det_n12=float(max(n12)), det_col_rise=rise(col), det_row_rise=rise(row))


def g_kalman(F, A, ctx):
    """Per-pixel Kalman filter with a random-walk prior over the registered frames: normalised innovation
    nu^2 = (y - x)^2 / (P + R), R = Poisson variance; mean nu^2 per step. Process noise q is fitted to the
    first step only (so a later rise means the change is accelerating or continuing)."""
    s = [a.mean() for a in A]
    Y = [a * (s[0] / m) for a, m in zip(A, s)]
    x = ndimage.gaussian_filter(Y[0], 1.0); P = np.clip(Y[0], 1, None) / 9.0
    nus = []
    q = 0.0
    for k in range(1, len(Y)):
        R = np.clip(Y[k], 1, None)
        nu2 = (Y[k] - x) ** 2 / (P + q + R)
        nus.append(float(nu2.mean() - 1))
        K = (P + q) / (P + q + R)
        x = x + K * (Y[k] - x); P = (1 - K) * (P + q)
        if k == 1:
            q = max(0.0, float(((Y[1] - Y[0]) ** 2 - Y[0] - Y[1]).mean()) / 2)
    nus = np.array(nus)
    return dict(kal_nu_mean=float(nus.mean()), kal_nu_last=float(nus[-1]), kal_nu_max=float(nus.max()),
                kal_nu_trend=float(np.polyfit(np.arange(len(nus)), nus, 1)[0]))


def g_gp(F, A, ctx):
    """GP on the IC-GN residual field 0 -> last: fitted signal-to-noise and length scale. A
    coherent local deformation (damage) has a signal part; pure noise does not."""
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
    a = ndimage.gaussian_filter(A[0] / A[0].mean(), 0.7); b = ndimage.gaussian_filter(A[-1] / A[-1].mean(), 0.7)
    p, z, conv, X, Y = _icgn_pair(a, b)
    ok = np.isfinite(p).all(1) & (np.abs(p[:, [0, 3]]) < 6).all(1)
    if ok.sum() < 8:
        return dict(gp_snr=0.0, gp_ls=0.0)
    Xs = np.stack([X.ravel()[ok], Y.ravel()[ok]], 1).astype(float)
    U = p[ok, 0] - np.median(p[ok, 0])
    k = ConstantKernel(0.01, (1e-6, 10)) * RBF(20.0, (4, 200)) + WhiteKernel(0.01, (1e-6, 10))
    gp = GaussianProcessRegressor(k, normalize_y=False, n_restarts_optimizer=0).fit(Xs, U)
    kk = gp.kernel_
    sf2, ls, noise = kk.k1.k1.constant_value, kk.k1.k2.length_scale, kk.k2.noise_level
    return dict(gp_snr=float(np.log10(sf2 / noise)), gp_ls=float(ls))


def g_rowscan(F, A, ctx):
    """Row-wise scan offsets on the IC-GN residual field (here: rows AND columns, i.e. detector lines)."""
    from .scan import scan_row_offsets
    a = ndimage.gaussian_filter(A[0] / A[0].mean(), 0.7); b = ndimage.gaussian_filter(A[-1] / A[-1].mean(), 0.7)
    p, z, conv, X, Y = _icgn_pair(a, b)
    U = p[:, 0].reshape(X.shape); V = p[:, 3].reshape(X.shape)
    r = scan_row_offsets(U, min_valid=3); c = scan_row_offsets(V.T, min_valid=3)
    return dict(row_off=float(np.sqrt(np.mean(r ** 2))), col_off=float(np.sqrt(np.mean(c ** 2))))


_NET = None


def g_unet(F, A, ctx):
    """Small displacement network (trained on speckle/SEM, never on TEM): mean predicted sigma and residual flow."""
    global _NET
    import torch
    from .displacement_net import build_model, dis_flow, features
    if _NET is None:
        _NET = build_model()
        import os
        path = (os.environ.get("TRACE_DISPLACEMENT_MODEL")
                or str(Path(__file__).resolve().parents[1] / "models" / "displacement_net.pt"))
        sd = torch.load(path, map_location="cpu")
        _NET.load_state_dict(sd.get("model", sd) if isinstance(sd, dict) else sd)
        _NET.eval()
    sig, res = [], []
    a8 = u8(ndimage.gaussian_filter(A[0], 1.0))
    for k in range(1, len(A)):
        b8 = u8(ndimage.gaussian_filter(A[k], 1.0))
        fl = dis_flow(a8, b8)
        x = torch.from_numpy(features(a8.astype(np.float32), b8.astype(np.float32), fl))[None]
        H, W = a8.shape
        ph, pw = (-H) % 4, (-W) % 4
        x = torch.nn.functional.pad(x, (0, pw, 0, ph), mode="reflect")
        with torch.no_grad():
            d, lv = _NET(x)
        sig.append(float(np.sqrt(np.exp(lv[0, :, :H, :W].numpy()).sum(0)).mean()))
        res.append(float(np.abs(d[0, :, :H, :W].numpy()).mean()))
    return dict(nn_sigma_max=float(max(sig)), nn_sigma_trend=float(sig[-1] - sig[0]), nn_resid=float(max(res)))


GROUPS = dict(drift=None, intensity=g_intensity, poisson=g_poisson, cusum=g_cusum, zncc=g_zncc, icgn=g_icgn, dis=g_dis,
              piv=g_piv, fft=g_fft, fmellin=g_fmellin, dots=g_dots, edges=g_edges, clahe=g_clahe,
              detector=g_detector, kalman=g_kalman, gp=g_gp, rowscan=g_rowscan, unet=g_unet)
GROUPS["drift"] = g_drift
GROUPS = {k: GROUPS[k] for k in list(GROUPS)[1:] + ["drift"]}  # drift last: it reads chi2 from poisson
# Default model: all groups except "intensity". Same dev score and test predictions, but a dimming electron
# source no longer flips predictions to "instrument" (scripts/source_dose.py). The kit series never dim.
DEFAULT_GROUPS = [g for g in GROUPS if g != "intensity"]


def case_features(F, stage_nm, pixel_A, groups=None, n_frames=None):
    """Feature dict {group: {name: value}} for one series. n_frames: use only the first n frames."""
    if n_frames:
        F, stage_nm = F[:n_frames], stage_nm[:n_frames]
    e0 = expected_shift(stage_nm, pixel_A)
    e, d = refine(F, e0)
    A, _ = align_all(F, e)
    ctx = dict(pixel_A=pixel_A, A_log=align_all(F, e0)[0], drift=d)
    out = {}
    names = list(groups or GROUPS)
    if "drift" in names and "poisson" not in names:
        g_poisson(F, A, ctx)
    for name in names:
        try:
            out[name] = GROUPS[name](F, A, ctx)
        except Exception as ex:  # a failing technique must not stop the run; it is reported as NaN
            out[name] = {"_error": str(ex)[:80]}
    return out
