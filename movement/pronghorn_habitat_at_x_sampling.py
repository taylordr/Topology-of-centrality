"""Habitat-at-x models as continuous forecasts: 2,000 sampled endpoints per pair.

With habitat at the start x only, the next-location model needs no habitat at the
endpoint y, so it is a closed-form distribution over y and can be sampled freely
(no MoveBench candidates, no rasters). Same pairs, folds and test set as
pronghorn_issf_habitat_at_x.py (pairs whose h(x) is known).

Forecasts compared (each fitted per month and year-round; terms and ridge chosen
on the validation 2-D energy score):

  kernel, 100        uniform over MoveBench's 100 candidates
  kernel, 2000       the tentative kernel itself (Gamma x von Mises), sampled
  y iSSF, 100        iSSF with habitat at y over the 100 candidates (reference)
  x iSSF, 100        iSSF with habitat at x over the 100 candidates
  x iSSF, 2000       the same fitted iSSF, converted to its exact distribution
                     (Avgar et al. 2016): step ~ Gamma(k0 + b_log l, 1/(1/s0 - b_l)),
                     turn ~ von Mises (tentative, turn and heading terms combined),
                     coefficients depending on h(x) through the interactions
  x gamma ML, 2000   direct maximum likelihood: log shape, log scale and the
                     von Mises natural parameters linear in h(x)
  x lognormal ML, 2000  as above with a log-normal step length (mean and log sd of
                     log step linear in h(x))

Term sets mirror the iSSF ones: "move" (constant step distribution, turn symmetric
about 0), "angle" (+ turn asymmetry and preferred heading), "angle_int" (+ all
parameters linear in h(x)); the ridge penalizes the h(x) slopes.

Sampled forecasts are scored with Monte Carlo energy scores, E|X-y| - 1/2 E|X-X'|,
with E|X-X'| over 20 shifted pairings of the 2,000 samples (unbiased).

Usage:
    export MOVEBENCH_DATA_ROOT=/path/to/data
    python movement/pronghorn_habitat_at_x_sampling.py
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import figstyle  # noqa: E402,F401
import matplotlib.pyplot as plt  # noqa: E402
import pronghorn_issf_monthly_cv as cv  # noqa: E402
from pronghorn_issf_monthly_cv import (MONTHS, TERMS, INTER, RIDGES, features, fit, predict,  # noqa: E402
                                       scores, tune, boot_ci, N_BOOT, SEED, FRAC)
from pronghorn_monthly_histograms_pred import draw  # noqa: E402
from movebench import Study  # noqa: E402

NS = 2000
NSHIFT = 20
RES = os.path.join(HERE, "results")
FIGDIR = os.path.join(os.path.dirname(HERE), "figures")
MODELS = ["kernel_100", "kernel_2000", "y_issf_100", "x_issf_100", "x_issf_2000",
          "x_gamma_ml_2000", "x_lognormal_ml_2000"]
NICE = {"kernel_100": "kernel, 100 cand.", "kernel_2000": "kernel, 2000 samples",
        "y_issf_100": "y iSSF, 100 cand.", "x_issf_100": "x iSSF, 100 cand.",
        "x_issf_2000": "x iSSF, 2000 samples", "x_gamma_ml_2000": "x gamma ML, 2000",
        "x_lognormal_ml_2000": "x log-normal ML, 2000"}
COL = {"kernel_100": "#9c9c9c", "kernel_2000": "#5c5c5c", "y_issf_100": "#008a17",
       "x_issf_100": "#f8b27a", "x_issf_2000": "#f47230", "x_gamma_ml_2000": "#9d5cf0",
       "x_lognormal_ml_2000": "#257de0"}


# --------------------------------------------------------------------------- scoring
def es_samples(sx, sy, truth):
    """MC energy score; sx, sy [B, N] sample coordinates (m), truth [B, 2]."""
    t1 = np.hypot(sx - truth[:, :1], sy - truth[:, 1:]).mean(1)
    t2 = np.mean([np.hypot(sx - np.roll(sx, s, 1), sy - np.roll(sy, s, 1)).mean(1)
                  for s in range(1, NSHIFT + 1)], 0)
    return t1 - 0.5 * t2


def es1_samples(x, y, dist):
    t1 = dist(x, y[:, None]).mean(1)
    t2 = np.mean([dist(x, np.roll(x, s, 1)).mean(1) for s in range(1, NSHIFT + 1)], 0)
    return t1 - 0.5 * t2


lin = lambda a, b: np.abs(a - b)
circ = lambda a, b: np.abs(np.angle(np.exp(1j * (a - b))))


def sample(par, rng):
    """par: dict with 'family' and per-pair arrays; returns step (m), heading, east, north [B, NS]."""
    B = len(par["kappa"])
    if par["family"] == "gamma":
        l = rng.gamma(par["shape"][:, None], par["scale"][:, None], (B, NS))
    else:
        l = np.exp(par["mu_log"][:, None] + par["sd_log"][:, None] * rng.standard_normal((B, NS)))
    ta = rng.vonmises(par["mu"][:, None], np.maximum(par["kappa"], 1e-8)[:, None], (B, NS))
    h = np.mod(par["bearing"][:, None] + ta, 2 * np.pi)
    return l, h, l * np.sin(h), l * np.cos(h)


def score_samples(par, d, rng):
    l, h, e, n = sample(par, rng)
    return dict(es_2d=es_samples(e, n, d["truth"]), crps_step=es1_samples(l, d["sl"], lin),
                es_dir=es1_samples(h, d["head"], circ)), (l, h)


# --------------------------------------------------------------------------- closed form of the iSSF
def issf_closed(theta, terms, ref, d, c, tent):
    k0, s0, kappa0, mu0 = tent
    idx = TERMS[terms]; k = len(idx)
    th = theta.numpy()
    a = np.zeros(6); a[idx] = th[c:c + k]
    G = np.zeros((6, c))
    if INTER[terms]:
        G[idx] = th[c + k:].reshape(k, c)
    hz = (d["hx"] - ref["env_mu"].numpy()) / ref["env_sd"].numpy()
    raw = (a[None] + hz @ G.T) / ref["mv_sd"].numpy()[None]       # per-pair raw coefficients
    shape = k0 + raw[:, 1]
    rate = 1.0 / s0 - raw[:, 0]
    Z = kappa0 * np.exp(-1j * mu0) + (raw[:, 2] - 1j * raw[:, 3]) + (raw[:, 4] - 1j * raw[:, 5]) * np.exp(1j * d["bearing"])
    bad = (shape <= 0) | (rate <= 0)
    return dict(family="gamma", shape=np.maximum(shape, 1e-3), scale=1.0 / np.maximum(rate, 1e-9),
                kappa=np.abs(Z), mu=-np.angle(Z), bearing=d["bearing"], n_invalid=int(bad.sum()))


def kernel_closed(d, tent):
    k0, s0, kappa0, mu0 = tent
    B = len(d["sl"])
    return dict(family="gamma", shape=np.full(B, k0), scale=np.full(B, s0), kappa=np.full(B, kappa0),
                mu=np.full(B, mu0), bearing=d["bearing"])


# --------------------------------------------------------------------------- direct maximum likelihood
ROWS = 6   # p1, p2 (step), eta1..eta4 (von Mises natural parameters: cos turn, sin turn, cos head, sin head)
ALLOWED_DIR = {"move": [2], "angle": [2, 3, 4, 5], "angle_int": [2, 3, 4, 5]}


def ml_fit(family, terms, d, lam):
    c = d["hz"].shape[1]
    X = torch.from_numpy(np.c_[np.ones(len(d["sl"])), d["hz"]])
    lk = torch.from_numpy(np.log(d["sl"] / 1000))
    ta = torch.from_numpy(d["turn"]); b = torch.from_numpy(d["bearing"])
    mask = torch.zeros(ROWS, 1 + c, dtype=torch.float64)
    mask[[0, 1], 0] = 1
    mask[ALLOWED_DIR[terms], 0] = 1
    if terms == "angle_int":
        mask[:, 1:] = 1
    W0 = torch.zeros(ROWS, 1 + c, dtype=torch.float64)
    if family == "lognormal":
        W0[0, 0], W0[1, 0] = lk.mean(), torch.log(lk.std())
    else:
        lkm = torch.exp(lk); m, v = lkm.mean(), lkm.var()
        W0[0, 0], W0[1, 0] = torch.log(m * m / v), torch.log(v / m)
    W = W0.clone().requires_grad_(True)
    opt = torch.optim.LBFGS([W], lr=1, max_iter=500, tolerance_grad=1e-10, tolerance_change=1e-13,
                            history_size=50, line_search_fn="strong_wolfe")

    def nll():
        P = X @ (W * mask).T
        if family == "lognormal":
            mu, lsd = P[:, 0], P[:, 1]
            ll_s = -lk - lsd - 0.5 * np.log(2 * np.pi) - 0.5 * ((lk - mu) / torch.exp(lsd)) ** 2
        else:
            ks, lsc = torch.exp(P[:, 0]), P[:, 1]
            ll_s = (ks - 1) * lk - torch.exp(lk - lsc) - ks * lsc - torch.lgamma(ks)
        e1, e2, e3, e4 = P[:, 2], P[:, 3], P[:, 4], P[:, 5]
        zr = e1 + e3 * torch.cos(b) + e4 * torch.sin(b)
        zi = -e2 + e3 * torch.sin(b) - e4 * torch.cos(b)
        kap = torch.sqrt(zr ** 2 + zi ** 2 + 1e-12)
        ll_d = zr * torch.cos(ta) - zi * torch.sin(ta) - np.log(2 * np.pi) - (torch.log(torch.special.i0e(kap)) + kap)
        return -(ll_s + ll_d).mean()

    def closure():
        opt.zero_grad()
        loss = nll() + lam * ((W * mask)[:, 1:] ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return (W * mask).detach().numpy()


def ml_params(family, W, d):
    X = np.c_[np.ones(len(d["sl"])), d["hz"]]
    P = X @ W.T
    Z = (P[:, 2] - 1j * P[:, 3]) + (P[:, 4] - 1j * P[:, 5]) * np.exp(1j * d["bearing"])
    out = dict(family=family, kappa=np.abs(Z), mu=-np.angle(Z), bearing=d["bearing"])
    if family == "lognormal":   # fitted in log km
        out.update(mu_log=P[:, 0] + np.log(1000), sd_log=np.exp(P[:, 1]))
    else:
        out.update(shape=np.exp(P[:, 0]), scale=np.exp(P[:, 1]) * 1000)
    return out


# --------------------------------------------------------------------------- main
def main():
    rng = np.random.default_rng(SEED)
    study = Study(cv.STUDY_ID, release="1.0.0")
    sel, names = cv.load_pairs(study)
    c = len(names)
    n = len(sel["month"])
    perm = np.random.default_rng(SEED).permutation(n)
    n_tr, n_va = int(FRAC[0] * n), int(FRAC[1] * n)
    fold = np.empty(n, dtype=object)
    fold[perm[:n_tr]], fold[perm[n_tr:n_tr + n_va]], fold[perm[n_tr + n_va:]] = "train", "validation", "test"
    has = torch.isfinite(sel["env_start"]).all(1).numpy()

    sel_x = dict(sel)
    sel_x["env"] = torch.nan_to_num(sel["env_start"])[:, :, None].expand_as(sel["env"]).contiguous()
    man = json.load(open(os.path.join(study.study_dir, "manifest.json")))["preparation"][cv.TIMESCALE]["sampler"]
    k0, _, s0 = man["gamma"]["params"]
    kappa0, mu0, _ = man["vonmises"]["params"]
    tent = (k0, s0, kappa0, mu0)

    sl_all = sel["step_length_m"][:, -1].double().numpy()
    head_all = np.mod(sel["heading"][:, -1].double().numpy(), 2 * np.pi)
    turn_all = sel["turn_angle_rad"][:, -1].double().numpy()
    bear_all = np.mod(head_all - turn_all, 2 * np.pi)
    hx_all = torch.nan_to_num(sel["env_start"]).double().numpy()
    truth_all = sel["truth_xy_m"].double().numpy()

    def pack(idx, ref_ml=None):
        d = dict(sl=sl_all[idx], head=head_all[idx], turn=turn_all[idx], bearing=bear_all[idx],
                 hx=hx_all[idx], truth=truth_all[idx])
        if ref_ml is None:
            ref_ml = (d["hx"].mean(0), d["hx"].std(0))
        d["hz"] = (d["hx"] - ref_ml[0]) / ref_ml[1]
        return d, ref_ml

    groups = [("year_round", np.ones(n, bool))] + [(m, sel["month"] == i + 1) for i, m in enumerate(MONTHS)]
    test, chosen, hist = {}, [], {}
    check = []
    for gname, mask in groups:
        mask = mask & has
        tr, va, te = (np.where(mask & (fold == f))[0] for f in ["train", "validation", "test"])
        dtr, ref_ml = pack(tr)
        dva, _ = pack(va, ref_ml)
        dte, _ = pack(te, ref_ml)
        sc, pars = {}, {}

        # discrete iSSF models over the candidates (as in pronghorn_issf_habitat_at_x.py)
        for v, data in [("y", sel), ("x", sel_x)]:
            _, best, ref = tune(data, tr, va)
            theta, _ = fit(best.terms, features(data, tr, ref)[0], best.ridge)
            Xte = features(data, te, ref)[0]
            P = predict(theta, best.terms, Xte)
            sc[f"{v}_issf_100"] = scores(P, sel, te)
            chosen.append(dict(model=gname, forecast=f"{v}_issf", terms=best.terms, ridge=best.ridge))
            if v == "y":
                sc["kernel_100"] = scores(predict(None, None, Xte), sel, te)
            else:
                # exact distribution of the same fitted model, sampled
                pars["x_issf_2000"] = issf_closed(theta, best.terms, ref, dte, c, tent)
                cand_l = sel["step_length_m"][te][:, :-1].double().numpy()
                check.append(dict(model=gname, discrete_mean_step=(P * cand_l).sum(1).mean(),
                                  closed_mean_step=(pars["x_issf_2000"]["shape"] * pars["x_issf_2000"]["scale"]).mean(),
                                  n_invalid=pars["x_issf_2000"]["n_invalid"]))
        pars["kernel_2000"] = kernel_closed(dte, tent)

        # direct maximum likelihood, tuned on validation energy score
        for fam in ["gamma", "lognormal"]:
            grid = []
            for terms in TERMS:
                for lam in (RIDGES if terms == "angle_int" else [0.0]):
                    W = ml_fit(fam, terms, dtr, lam)
                    es = score_samples(ml_params(fam, W, dva), dva, np.random.default_rng(1))[0]["es_2d"].mean()
                    grid.append((es, terms, lam, W))
            es, terms, lam, W = min(grid, key=lambda g: g[0])
            pars[f"x_{fam}_ml_2000"] = ml_params(fam, W, dte)
            chosen.append(dict(model=gname, forecast=f"x_{fam}_ml", terms=terms, ridge=lam))

        for mname, par in pars.items():
            sc[mname], (l, h) = score_samples(par, dte, rng)
            if gname != "year_round" and mname in ("x_issf_2000", "x_lognormal_ml_2000", "x_gamma_ml_2000"):
                hist[(gname, mname)] = (l / 1000, h)
        for mname in MODELS:
            test[(gname, mname)] = (te, sc[mname])
        if gname != "year_round":
            hist[(gname, "truth")] = (dte["sl"] / 1000, dte["head"])
        print(f"  {gname:10s} done: " + ", ".join(f"{x['forecast']}={x['terms']}/{x['ridge']:g}"
                                                  for x in chosen if x["model"] == gname), flush=True)

    print("\nclosed form vs discrete iSSF (habitat at x), mean predicted step on test pairs (m):")
    print(pd.DataFrame(check).round(0).to_string(index=False))

    # monthly models combined
    te_all = test[("year_round", "kernel_100")][0]
    pos = {p: i for i, p in enumerate(te_all)}
    for mname in MODELS:
        s_ = {k: np.empty(len(te_all)) for k in test[("year_round", mname)][1]}
        for m in MONTHS:
            te, s = test[(m, mname)]
            for k in s_:
                s_[k][[pos[p] for p in te]] = s[k]
        test[("monthly", mname)] = (te_all, s_)

    def mean_ci(a):
        i = rng.integers(0, len(a), (N_BOOT, len(a)))
        return a.mean(), *np.percentile(a[i].mean(1), [2.5, 97.5])

    rows = []
    for scope in ["year_round", "monthly"] + MONTHS:
        for metric in ["es_2d", "crps_step", "es_dir"]:
            base = test[(scope, "kernel_100")][1][metric]
            for mname in MODELS:
                a = test[(scope, mname)][1][metric]
                imp, lo, hi = (0.0, 0.0, 0.0) if mname == "kernel_100" else boot_ci(base, a, rng)
                m_, mlo, mhi = mean_ci(a)
                rows.append(dict(scope=scope, model=mname, metric=metric, score=m_, score_lo=mlo, score_hi=mhi,
                                 pct_better_than_kernel_100=imp, ci_lo=lo, ci_hi=hi))
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(RES, "pronghorn_habitat_at_x_sampling_test.csv"), index=False)
    pd.DataFrame(chosen).to_csv(os.path.join(RES, "pronghorn_habitat_at_x_sampling_selected.csv"), index=False)
    pd.DataFrame(check).to_csv(os.path.join(RES, "pronghorn_habitat_at_x_sampling_closed_form_check.csv"), index=False)

    print(f"\nTest set: {len(te_all)} pairs. Score (lower is better), % better than kernel_100 [95% CI]")
    for scope in ["year_round", "monthly"]:
        print(f" {scope}")
        for metric in ["es_2d", "crps_step", "es_dir"]:
            t = res[(res.scope == scope) & (res.metric == metric)].set_index("model")
            for mname in MODELS:
                r = t.loc[mname]
                print(f"   {metric:9s} {mname:20s} {r.score:9.4f}  {r.pct_better_than_kernel_100:+6.2f}% "
                      f"[{r.ci_lo:+.2f}, {r.ci_hi:+.2f}]")
    print("\nSelected"); print(pd.DataFrame(chosen).to_string(index=False))

    cache = os.environ.get("HIST_CACHE")   # optional: keep samples for redrawing (large; not in git)
    if cache:
        np.savez(cache, **{f"{g}|{m}|{i}": v.astype(np.float32) for (g, m), t in hist.items() for i, v in enumerate(t)})
    make_figure(res)
    hist_figures(hist)


def hist_figures(hist):
    for mname, label, fname in [("x_lognormal_ml_2000", "x, log-normal, 2000 samples", "lognormal"),
                                ("x_gamma_ml_2000", "x, gamma, 2000 samples", "gamma"),
                                ("x_issf_2000", "x iSSF, 2000 samples", "issf")]:
        f = {}
        for m in MONTHS:
            tk, th = hist[(m, "truth")]
            l, h = hist[(m, mname)]
            f.update({f"{m}_true_km": tk, f"{m}_true_head": th, f"{m}_cand_km": l,
                      f"{m}_cand_head": h, f"{m}_P": np.full(l.shape, 1.0 / l.shape[1])})
        draw(f, os.path.join(FIGDIR, f"pronghorn_monthly_histograms_pred_x_{fname}_2000.png"), label, xmax=12)


def make_figure(res):
    fig = plt.figure(figsize=(22, 12))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1])
    order = MODELS
    for k, (metric, ylab, scale) in enumerate([("es_2d", "endpoint energy score (km)", 1000),
                                               ("crps_step", "step-length CRPS (km)", 1000),
                                               ("es_dir", "direction energy score (rad)", 1)]):
        a = fig.add_subplot(gs[0, k])
        for j, mname in enumerate(order):
            for scope, off, filled in [("year_round", -0.15, False), ("monthly", 0.15, True)]:
                r = res[(res.scope == scope) & (res.model == mname) & (res.metric == metric)].iloc[0]
                a.errorbar(j + off, r.score / scale, yerr=[[(r.score - r.score_lo) / scale],
                                                           [(r.score_hi - r.score) / scale]],
                           fmt="o", ms=7, capsize=3, color=COL[mname], mfc=COL[mname] if filled else "white")
        a.set_xticks(range(len(order))); a.set_xticklabels([NICE[m] for m in order], rotation=35, ha="right", fontsize=8)
        a.set_ylabel(ylab)
        a.set_title(f"({'abc'[k]}) {ylab.split(' (')[0]}, test set")
    fig.text(0.5, 0.965, "open: year-round model; filled: monthly models", ha="center", fontsize=9)

    a = fig.add_subplot(gs[1, :])
    x = np.arange(12)
    show = ["y_issf_100", "x_issf_100", "x_issf_2000", "x_gamma_ml_2000", "x_lognormal_ml_2000", "kernel_2000"]
    t = res[(res.metric == "es_2d") & res.scope.isin(MONTHS)]
    for j, mname in enumerate(show):
        s = t[t.model == mname].set_index("scope").loc[MONTHS]
        off = (j - (len(show) - 1) / 2) * 0.13
        a.errorbar(x + off, s.pct_better_than_kernel_100, yerr=[s.pct_better_than_kernel_100 - s.ci_lo,
                   s.ci_hi - s.pct_better_than_kernel_100], fmt="o", ms=5, capsize=2, color=COL[mname],
                   label=NICE[mname])
    a.axhline(0, color="#9c9c9c", lw=1)
    a.set_xticks(x); a.set_xticklabels(MONTHS)
    a.set_ylabel("% better than kernel (100)")
    a.set_title("(d) endpoint energy score by month, % better than kernel with 100 candidates (paired 95% CI)")
    a.legend(fontsize=8, ncol=6, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    path = os.path.join(FIGDIR, "pronghorn_habitat_at_x_sampling.png")
    fig.savefig(path, dpi=140)
    plt.close(fig)
    print("wrote", path)


if __name__ == "__main__":
    main()
