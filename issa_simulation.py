"""Animal movement simulation and integrated step selection analysis (iSSA).

Reference: T. Avgar, J. R. Potts, M. A. Lewis and M. S. Boyce (2016),
"Integrated step selection analysis: bridging the gap between resource
selection and animal movement", Methods in Ecology and Evolution 7(5):619-630.

Model (integrated step selection function, iSSF). Given the animal's current
position x and heading, the next position y has density

    u(y | x, heading)  ∝  phi(l, alpha | theta) * w(y),

where l = |y - x| is the step length, alpha the turning angle, phi the
selection-free movement kernel and w(y) = exp(beta * h(y)) the habitat
selection function for a habitat covariate h. Here

    phi:  step length l ~ Gamma(shape k, scale s),
          turning angle alpha ~ von Mises(0, kappa).

Experiment.
 1. Landscape: a Gaussian random field h on a periodic L x L grid (torus),
    standardized to mean 0 and SD 1.
 2. Simulation: each step draws many candidate steps from phi and keeps one
    with probability proportional to w(endpoint). As the number of candidates
    grows this is an exact draw from the iSSF.
 3. Fitting (Avgar et al. 2016): fit a tentative gamma to the observed step
    lengths and use uniform turning angles; draw K available steps per
    observed step; fit conditional logistic regression on
        h(end), log(l), l, cos(alpha);
    and correct the tentative movement parameters:
        k_hat     = k_tent + beta_log(l)
        1/s_hat   = 1/s_tent - beta_l
        kappa_hat = beta_cos(alpha)        (uniform tentative turning angles)
 4. Comparisons, over replicate tracks and several true selection strengths:
      * habitat selection: iSSA vs a traditional SSA with habitat only;
      * movement: iSSA-corrected kernel vs the kernel fitted directly to the
        observed steps (which is biased by habitat selection);
      * utilization distribution (UD): the long-run UD of the true process vs
        (i) the UD simulated from the fitted iSSF, (ii) the naive RSF map
        w / sum(w) and (iii) w^2 / sum(w^2), the small-step limit of the
        steady state (Moorcroft & Barnett 2008; Potts et al. 2014).

      * how the UD exponent γ in UD ∝ w^γ moves from 2 to 1 as the mean
        step grows relative to the habitat correlation length.

Writes figures/issa_experiment.png and CSVs to issa/.

Usage:
    python issa_simulation.py               # full experiment (~2 min)
    python issa_simulation.py --quick       # fewer replicates
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import logsumexp

import figstyle  # noqa: F401  (font scaling, tight bbox)
import matplotlib.pyplot as plt

OUT_DIR = "issa"
FIG_DIR = "figures"


# ---------------------------------------------------------------------------
# Landscape
# ---------------------------------------------------------------------------
def gaussian_field(L, corr_len, rng):
    """Periodic Gaussian random field on an L x L grid, mean 0, SD 1."""
    noise = rng.standard_normal((L, L))
    k = np.fft.fftfreq(L) * 2 * np.pi
    kx, ky = np.meshgrid(k, k)
    filt = np.exp(-0.5 * (kx ** 2 + ky ** 2) * corr_len ** 2)
    f = np.real(np.fft.ifft2(np.fft.fft2(noise) * filt))
    return (f - f.mean()) / f.std()


def lookup(h, x, y):
    """Covariate at (unwrapped) positions on the torus, bilinear interpolation
    between cell centres (cell (i, j) has centre (j + 0.5, i + 0.5))."""
    L = h.shape[0]
    xs, ys = x - 0.5, y - 0.5
    x0, y0 = np.floor(xs), np.floor(ys)
    fx, fy = xs - x0, ys - y0
    i0, j0 = y0.astype(int) % L, x0.astype(int) % L
    i1, j1 = (i0 + 1) % L, (j0 + 1) % L
    return ((1 - fy) * ((1 - fx) * h[i0, j0] + fx * h[i0, j1])
            + fy * ((1 - fx) * h[i1, j0] + fx * h[i1, j1]))


# ---------------------------------------------------------------------------
# Simulation of the iSSF
# ---------------------------------------------------------------------------
def simulate(h, beta, shape, scale, kappa, n_steps, n_animals, rng,
             n_cand=200, burn_in=0):
    """Simulate n_animals independent iSSF tracks in parallel.

    Returns x, y of shape (n_animals, n_steps + 1) (unwrapped coordinates).
    """
    L = h.shape[0]
    total = n_steps + burn_in
    x = np.empty((n_animals, total + 1))
    y = np.empty((n_animals, total + 1))
    x[:, 0] = rng.uniform(0, L, n_animals)
    y[:, 0] = rng.uniform(0, L, n_animals)
    heading = rng.uniform(-np.pi, np.pi, n_animals)
    for t in range(total):
        sl = rng.gamma(shape, scale, (n_animals, n_cand))
        ta = rng.vonmises(0.0, kappa, (n_animals, n_cand)) if kappa > 0 \
            else rng.uniform(-np.pi, np.pi, (n_animals, n_cand))
        hd = heading[:, None] + ta
        cx = x[:, t, None] + sl * np.cos(hd)
        cy = y[:, t, None] + sl * np.sin(hd)
        logw = beta * lookup(h, cx, cy)
        # Gumbel-max trick: sample candidate with prob ∝ exp(logw)
        pick = np.argmax(logw + rng.gumbel(size=logw.shape), axis=1)
        idx = np.arange(n_animals)
        x[:, t + 1] = cx[idx, pick]
        y[:, t + 1] = cy[idx, pick]
        heading = hd[idx, pick]
    return x[:, burn_in:], y[:, burn_in:]


# ---------------------------------------------------------------------------
# Conditional logistic regression (one stratum per observed step)
# ---------------------------------------------------------------------------
def clogit(X, n_iter=50, tol=1e-9):
    """X: (strata, 1 + K, p); index 0 of each stratum is the used step.

    Returns (beta, standard errors, log-likelihood).
    """
    S, J, p = X.shape
    b = np.zeros(p)
    for _ in range(n_iter):
        eta = X @ b
        lse = logsumexp(eta, axis=1, keepdims=True)
        P = np.exp(eta - lse)                         # (S, J)
        xbar = np.einsum("sj,sjp->sp", P, X)
        grad = (X[:, 0, :] - xbar).sum(0)
        Exx = np.einsum("sj,sjp,sjq->pq", P, X, X)
        H = -(Exx - xbar.T @ xbar)
        step = np.linalg.solve(H, grad)
        b = b - step
        if np.max(np.abs(step)) < tol:
            break
    eta = X @ b
    ll = (eta[:, 0] - logsumexp(eta, axis=1)).sum()
    se = np.sqrt(np.diag(np.linalg.inv(-H)))
    return b, se, ll


# ---------------------------------------------------------------------------
# iSSA on one track
# ---------------------------------------------------------------------------
def steps_from_track(x, y):
    dx, dy = np.diff(x), np.diff(y)
    sl = np.hypot(dx, dy)
    hd = np.arctan2(dy, dx)
    ta = np.angle(np.exp(1j * np.diff(hd)))           # turn of step t vs t-1
    # use steps 1..n-1 (the first step has no turning angle)
    return dict(x0=x[1:-1], y0=y[1:-1], sl=sl[1:], ta=ta,
                prev_hd=hd[:-1], x1=x[2:], y1=y[2:])


def issa(h, x, y, K, rng):
    """Fit iSSA and a habitat-only SSA to one track."""
    st = steps_from_track(x, y)
    n = len(st["sl"])
    # tentative (observed) step-length distribution: gamma MLE, loc = 0
    k_t, _, s_t = stats.gamma.fit(st["sl"], floc=0)
    # available steps: tentative gamma lengths, uniform turning angles
    sl_a = rng.gamma(k_t, s_t, (n, K))
    ta_a = rng.uniform(-np.pi, np.pi, (n, K))
    hd_a = st["prev_hd"][:, None] + ta_a
    xa = st["x0"][:, None] + sl_a * np.cos(hd_a)
    ya = st["y0"][:, None] + sl_a * np.sin(hd_a)

    SL = np.concatenate([st["sl"][:, None], sl_a], 1)
    TA = np.concatenate([st["ta"][:, None], ta_a], 1)
    HE = np.concatenate([lookup(h, st["x1"], st["y1"])[:, None],
                         lookup(h, xa, ya)], 1)

    X_full = np.stack([HE, np.log(SL), SL, np.cos(TA)], axis=-1)
    b, se, _ = clogit(X_full)
    b_ssa, se_ssa, _ = clogit(HE[..., None])

    return dict(
        beta_issa=b[0], se_issa=se[0],
        beta_ssa=b_ssa[0], se_ssa=se_ssa[0],
        shape_tent=k_t, scale_tent=s_t,
        shape_issa=k_t + b[1],
        scale_issa=1.0 / (1.0 / s_t - b[2]),
        kappa_issa=b[3],
        # naive movement estimates straight from the observed steps
        kappa_naive=vonmises_kappa(st["ta"]),
    )


def vonmises_kappa(ta):
    """MLE of kappa for a zero-mean von Mises (A1 inverse approximation)."""
    R = np.mean(np.cos(ta))
    if R < 0.53:
        return 2 * R + R ** 3 + 5 * R ** 5 / 6
    if R < 0.85:
        return -0.4 + 1.39 * R + 0.43 / (1 - R)
    return 1 / (R ** 3 - 4 * R ** 2 + 3 * R)


# ---------------------------------------------------------------------------
# Utilization distribution
# ---------------------------------------------------------------------------
def occupancy(h, x, y, smooth=1.0):
    L = h.shape[0]
    xi = np.floor(x.ravel()).astype(int) % L
    yi = np.floor(y.ravel()).astype(int) % L
    U = np.zeros((L, L))
    np.add.at(U, (yi, xi), 1)
    if smooth > 0:  # light periodic Gaussian smoothing to reduce noise
        k = np.fft.fftfreq(L) * 2 * np.pi
        kx, ky = np.meshgrid(k, k)
        U = np.real(np.fft.ifft2(np.fft.fft2(U)
                                 * np.exp(-0.5 * (kx ** 2 + ky ** 2) * smooth ** 2)))
    U = np.clip(U, 0, None)
    return U / U.sum()


def ud_metrics(U, V):
    r = np.corrcoef(U.ravel(), V.ravel())[0, 1]
    bc = np.sum(np.sqrt(U * V))  # Bhattacharyya coefficient (1 = identical)
    return r, bc


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--seed", type=int, default=2016)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(FIG_DIR, exist_ok=True)

    # True selection-free movement kernel and landscape
    L, corr_len = 100, 4.0
    shape0, scale0, kappa0 = 2.0, 1.5, 1.0     # mean step = 3 cells
    betas = [0.0, 1.0, 2.0]
    n_rep = 8 if args.quick else 30
    n_steps = 1000 if args.quick else 2000
    K = 20                                     # available steps per used step

    h = gaussian_field(L, corr_len, rng)
    print(f"Landscape {L}x{L}, correlation length {corr_len}; "
          f"kernel Gamma(k={shape0}, s={scale0}) [mean {shape0*scale0}], "
          f"von Mises kappa={kappa0}")

    # ---- Experiment 1: parameter recovery ---------------------------------
    rows = []
    for beta in betas:
        x, y = simulate(h, beta, shape0, scale0, kappa0, n_steps, n_rep, rng,
                        burn_in=100)
        for r in range(n_rep):
            res = issa(h, x[r], y[r], K, rng)
            res.update(beta_true=beta, rep=r)
            rows.append(res)
    df = pd.DataFrame(rows)
    df["mean_sl_tent"] = df.shape_tent * df.scale_tent
    df["mean_sl_issa"] = df.shape_issa * df.scale_issa
    df.to_csv(os.path.join(OUT_DIR, "issa_recovery.csv"), index=False)

    summ = df.groupby("beta_true").agg(
        beta_issa=("beta_issa", "mean"), beta_issa_sd=("beta_issa", "std"),
        beta_ssa=("beta_ssa", "mean"), beta_ssa_sd=("beta_ssa", "std"),
        mean_sl_naive=("mean_sl_tent", "mean"),
        mean_sl_issa=("mean_sl_issa", "mean"),
        mean_sl_issa_sd=("mean_sl_issa", "std"),
        shape_issa=("shape_issa", "mean"), scale_issa=("scale_issa", "mean"),
        kappa_naive=("kappa_naive", "mean"),
        kappa_issa=("kappa_issa", "mean"), kappa_issa_sd=("kappa_issa", "std"))
    pd.set_option("display.width", 200)
    print(f"\nParameter recovery ({n_rep} tracks x {n_steps} steps, K={K})")
    print(f"truth: shape {shape0}, scale {scale0}, mean step "
          f"{shape0*scale0:.2f}, kappa {kappa0}")
    print(summ.round(3).to_string())
    cover = df.assign(cov=lambda d: (np.abs(d.beta_issa - d.beta_true)
                                     < 1.96 * d.se_issa)).groupby("beta_true")["cov"].mean()
    print("\n95% CI coverage of beta (iSSA):", cover.round(2).to_dict())

    # ---- Experiment 2: utilization distribution ---------------------------
    beta_ud = 1.0
    n_an, t_ud = (100, 1000) if args.quick else (200, 2000)
    xs, ys = simulate(h, beta_ud, shape0, scale0, kappa0, t_ud, n_an, rng,
                      burn_in=200)
    U_true = occupancy(h, xs, ys)
    # fitted iSSF: median estimates over the beta = beta_ud replicates
    fit = df[df.beta_true == beta_ud].median(numeric_only=True)
    xf, yf = simulate(h, fit.beta_issa, fit.shape_issa, fit.scale_issa,
                      max(fit.kappa_issa, 0), t_ud, n_an, rng, burn_in=200)
    U_fit = occupancy(h, xf, yf)
    # independent replicate of the true process (Monte Carlo noise floor)
    xr, yr = simulate(h, beta_ud, shape0, scale0, kappa0, t_ud, n_an, rng,
                      burn_in=200)
    U_rep = occupancy(h, xr, yr)
    w = np.exp(beta_ud * h)
    preds = {"true process (replicate)": U_rep,
             "fitted iSSF (simulated)": U_fit,
             "naive RSF  w/Σw": w / w.sum(),
             "w²/Σw²": w ** 2 / (w ** 2).sum()}
    ud_rows = []
    print(f"\nUtilization distribution (beta={beta_ud}, {n_an} animals x "
          f"{t_ud} steps)")
    for name, V in preds.items():
        r, bc = ud_metrics(U_true, V)
        ud_rows.append(dict(prediction=name, pearson_r=r, bhattacharyya=bc))
        print(f"  {name:26s} r = {r:.3f}   Bhattacharyya = {bc:.4f}")
    # log-log slope of UD against w: 1 = RSF, 2 = small-step limit
    m = U_true.ravel() > 0
    slope = np.polyfit(beta_ud * h.ravel()[m], np.log(U_true.ravel()[m]), 1)[0]
    print(f"  slope of log UD on log w: {slope:.2f}")
    pd.DataFrame(ud_rows).to_csv(os.path.join(OUT_DIR, "issa_ud.csv"),
                                 index=False)

    # ---- Experiment 3: UD exponent vs step scale ---------------------------
    # UD ∝ w^γ with γ → 2 for steps small relative to the habitat scale and
    # γ → 1 for large steps (each step then samples w almost independently).
    sweep = []
    print("\nUD exponent γ (log UD ~ γ log w) vs mean step / correlation length")
    for sc in [0.25, 0.5, 1.0, 2.0, 4.0, 8.0]:
        xg, yg = simulate(h, beta_ud, shape0, sc, kappa0, t_ud // 2, n_an,
                          rng, burn_in=200)
        Ug = occupancy(h, xg, yg)
        mg = Ug.ravel() > 0
        g = np.polyfit(beta_ud * h.ravel()[mg], np.log(Ug.ravel()[mg]), 1)[0]
        sweep.append(dict(mean_step=shape0 * sc,
                          step_over_corr=shape0 * sc / corr_len, gamma=g))
        print(f"  mean step {shape0*sc:5.1f}  ({shape0*sc/corr_len:4.2f} x corr)"
              f"  γ = {g:.2f}")
    sweep = pd.DataFrame(sweep)
    sweep.to_csv(os.path.join(OUT_DIR, "issa_ud_exponent.csv"), index=False)

    # ---- Figure ------------------------------------------------------------
    fig, ax = plt.subplots(2, 4, figsize=(24, 11.5))
    a = ax[0, 0]
    a.imshow(h, origin="lower", cmap="Greens", extent=[0, L, 0, L])
    tx, ty = xs[0, :400] % L, ys[0, :400] % L
    jump = np.hypot(np.diff(tx), np.diff(ty)) > L / 2
    tx, ty = tx.copy(), ty.copy()
    seg = np.split(np.arange(len(tx)), np.where(jump)[0] + 1)
    for s in seg:
        a.plot(tx[s], ty[s], "-", color="#d95f02", lw=1)
    a.set_title(f"(a) habitat h and a track (β = {beta_ud})")
    a.set_xticks([]); a.set_yticks([])

    a = ax[0, 1]
    off = 0.12
    for j, (col, lab, c) in enumerate([("beta_issa", "iSSA", "#1b9e77"),
                                        ("beta_ssa", "SSA (habitat only)", "#7570b3")]):
        for i, b in enumerate(betas):
            v = df.loc[df.beta_true == b, col]
            a.scatter(np.full(len(v), b + (j - 0.5) * 2 * off)
                      + rng.uniform(-0.03, 0.03, len(v)), v, s=10, color=c,
                      alpha=0.5, label=lab if i == 0 else None)
            a.errorbar(b + (j - 0.5) * 2 * off, v.mean(), yerr=v.std(),
                       fmt="o", color="k", ms=4, capsize=3)
    a.plot([-0.3, 2.3], [-0.3, 2.3], "k--", lw=1)
    a.set_xlabel("true β"); a.set_ylabel("estimated β")
    a.set_title("(b) habitat selection")
    a.legend(fontsize=8, loc="upper left")

    a = ax[0, 2]
    for j, (col, lab, c) in enumerate([("mean_sl_tent", "observed steps", "#e7298a"),
                                        ("mean_sl_issa", "iSSA-corrected", "#1b9e77")]):
        for i, b in enumerate(betas):
            v = df.loc[df.beta_true == b, col]
            a.errorbar(b + (j - 0.5) * 2 * off, v.mean(), yerr=v.std(), fmt="o",
                       color=c, capsize=3, label=lab if i == 0 else None)
    a.axhline(shape0 * scale0, color="k", ls="--", lw=1, label="truth")
    a.set_xlabel("true β"); a.set_ylabel("mean selection-free step length")
    a.set_title("(c) movement kernel")
    a.legend(fontsize=8)

    vmax = max(U_true.max(), U_fit.max())
    for a, U, t in [(ax[1, 0], U_true, "(e) UD, true process"),
                    (ax[1, 1], U_fit, "(f) UD, fitted iSSF")]:
        a.imshow(U, origin="lower", cmap="magma", vmin=0, vmax=vmax)
        a.set_title(t); a.set_xticks([]); a.set_yticks([])

    a = ax[1, 2]
    sel = rng.choice(L * L, 2000, replace=False)
    for name, c in [("fitted iSSF (simulated)", "#1b9e77"),
                    ("naive RSF  w/Σw", "#7570b3"),
                    ("w²/Σw²", "#e6ab02")]:
        r, _ = ud_metrics(U_true, preds[name])
        a.scatter(preds[name].ravel()[sel], U_true.ravel()[sel], s=4,
                  alpha=0.4, color=c, label=f"{name} (r={r:.2f})")
    lim = [U_true.max() * 1e-3, U_true.max() * 1.5]
    a.plot(lim, lim, "k--", lw=1)
    a.set_xscale("log"); a.set_yscale("log")
    a.set_xlim(lim); a.set_ylim(lim)
    a.set_xlabel("predicted UD"); a.set_ylabel("simulated UD")
    a.set_title("(g) UD predictions")
    a.legend(fontsize=7, loc="lower right", markerscale=3)

    a = ax[1, 3]
    a.plot(sweep.step_over_corr, sweep.gamma, "o-", color="#d95f02")
    a.axhline(1, color="#7570b3", ls=":", lw=1.5, label="RSF (γ = 1)")
    a.axhline(2, color="#e6ab02", ls=":", lw=1.5, label="small steps (γ = 2)")
    a.set_xscale("log"); a.set_ylim(0.8, 2.2)
    a.set_xlabel("mean step / habitat correlation length")
    a.set_ylabel("UD exponent γ")
    a.set_title("(h) UD ∝ w^γ")
    a.legend(fontsize=8)

    # top-right: kappa recovery
    a = ax[0, 3]
    for j, (col, lab, c) in enumerate([("kappa_naive", "observed steps", "#e7298a"),
                                        ("kappa_issa", "iSSA-corrected", "#1b9e77")]):
        for i, b in enumerate(betas):
            v = df.loc[df.beta_true == b, col]
            a.errorbar(b + (j - 0.5) * 2 * off, v.mean(), yerr=v.std(), fmt="o",
                       color=c, capsize=3, label=lab if i == 0 else None)
    a.axhline(kappa0, color="k", ls="--", lw=1, label="truth")
    a.set_xlabel("true β"); a.set_ylabel("turning concentration κ")
    a.set_title("(d) directional persistence")
    a.legend(fontsize=8)

    fig.tight_layout()
    out = os.path.join(FIG_DIR, "issa_experiment.png")
    fig.savefig(out, dpi=150)
    print(f"\nwrote {out}, {OUT_DIR}/issa_recovery.csv, {OUT_DIR}/issa_ud.csv")


if __name__ == "__main__":
    main()
