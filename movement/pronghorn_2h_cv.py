"""2-hour pronghorn movement forecasts with habitat at the start x (no rasters needed).

Data: movement/results/pronghorn_2h_pairs.csv (pronghorn_2h_data.py): non-overlapping
2-hour pairs with habitat at x, shuffled 60/20/20 train/validation/test.

Forecasts of the next location, all continuous and scored with 2,000 samples per pair:

  kernel       step ~ Gamma, turn ~ von Mises, fitted on all training pairs (the
               movement kernel: no habitat, no season, no time of day)
  gamma        step ~ Gamma(shape, scale), turn ~ von Mises, fitted by maximum likelihood
  lognormal    log step ~ Normal(mean, sd), turn ~ von Mises

For gamma and lognormal the parameters are linear (log-linear for positive ones) in
covariates z(x, t). Direction: density exp(a1 cos(turn) + a2 sin(turn) + a3 cos(heading)
+ a4 sin(heading)) normalized over the circle, i.e. a von Mises in the turning angle
(heading = start bearing + turn). Term sets, as in the iSSF analyses:

  move            constant step distribution; turn symmetric (a1 only)
  angle           + turn asymmetry and preferred heading (a1..a4)
  angle_int       + all parameters linear in habitat at x
  angle_int_time  + all parameters linear in habitat at x and time
                  (sin/cos local hour of day, sin/cos day of year)

Each is fitted per calendar month and year-round; term set and ridge (on the
covariate slopes) are chosen per model by the validation 2-D energy score.

Scores on the test set (lower is better): endpoint energy score (m), step-length
CRPS (m), direction energy score (rad, circular distance), Monte Carlo with 20 shifted
pairings of the 2,000 samples for E|X - X'|; bootstrap 95% intervals.

Usage: python movement/pronghorn_2h_cv.py
"""
import os
import sys

import numpy as np
import pandas as pd
import torch
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import figstyle  # noqa: E402,F401
import matplotlib.pyplot as plt  # noqa: E402
from pronghorn_2h_data import load, ENV  # noqa: E402
from pronghorn_monthly_histograms_pred import draw  # noqa: E402
from pronghorn_issf_time import LABEL  # noqa: E402

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
TIME = ["sin_hour", "cos_hour", "sin_doy", "cos_doy"]
TERMS = ["move", "angle", "angle_int", "angle_int_time"]
RIDGES = [0.0, 1e-4, 1e-3, 1e-2, 3e-2, 1e-1]
FAMILIES = ["gamma", "lognormal"]
NS, NSHIFT, N_BOOT, SEED = 2000, 20, 2000, 0
RES = os.path.join(HERE, "results")
FIG = os.path.join(os.path.dirname(HERE), "figures")
COL = {"kernel": "#9c9c9c", "gamma": "#9d5cf0", "lognormal": "#257de0", "true": "#191919"}
NICE = {"kernel": "movement kernel", "gamma": "gamma, habitat at x", "lognormal": "log-normal, habitat at x"}


# --------------------------------------------------------------------------- scores
def es_2d(sx, sy, truth):
    t1 = np.hypot(sx - truth[:, :1], sy - truth[:, 1:]).mean(1)
    t2 = np.mean([np.hypot(sx - np.roll(sx, s, 1), sy - np.roll(sy, s, 1)).mean(1)
                  for s in range(1, NSHIFT + 1)], 0)
    return t1 - 0.5 * t2


def es_1d(x, y, dist):
    return dist(x, y[:, None]).mean(1) - 0.5 * np.mean(
        [dist(x, np.roll(x, s, 1)).mean(1) for s in range(1, NSHIFT + 1)], 0)


lin = lambda a, b: np.abs(a - b)
circ = lambda a, b: np.abs(np.angle(np.exp(1j * (a - b))))


def sample(par, rng):
    B = len(par["kappa"])
    if par["family"] == "gamma":
        l = rng.gamma(par["shape"][:, None], par["scale"][:, None], (B, NS))
    else:
        l = np.exp(par["mu_log"][:, None] + par["sd_log"][:, None] * rng.standard_normal((B, NS)))
    ta = rng.vonmises(par["mu"][:, None], np.maximum(par["kappa"], 1e-8)[:, None], (B, NS))
    h = np.mod(par["bearing"][:, None] + ta, 2 * np.pi)
    return l, h


def score(par, d, rng):
    l, h = sample(par, rng)
    sc = dict(es_2d=es_2d(l * np.sin(h), l * np.cos(h), d["truth"]),
              crps_step=es_1d(l, d["step"], lin), es_dir=es_1d(h, d["head"], circ))
    return sc, (l, h)


# --------------------------------------------------------------------------- models
def kernel_fit(d):
    k, _, s = stats.gamma.fit(d["step"], floc=0)
    kap, mu, _ = stats.vonmises.fit(d["turn"], fscale=1)
    return dict(shape=k, scale=s, kappa=kap, mu=mu)


def kernel_params(kp, d):
    B = len(d["step"])
    return dict(family="gamma", shape=np.full(B, kp["shape"]), scale=np.full(B, kp["scale"]),
                kappa=np.full(B, kp["kappa"]), mu=np.full(B, kp["mu"]), bearing=d["bearing"])


def mask_for(terms, n_cov, n_env):
    m = np.zeros((6, 1 + n_cov))
    m[[0, 1], 0] = 1
    m[[2] if terms == "move" else [2, 3, 4, 5], 0] = 1
    if terms == "angle_int":
        m[:, 1:1 + n_env] = 1
    if terms == "angle_int_time":
        m[:, 1:] = 1
    return torch.from_numpy(m)


def ml_fit(family, terms, d, lam):
    """Rows of W: step p1, p2; von Mises a1..a4. Columns: intercept, covariates."""
    Z = d["z"]
    X = torch.from_numpy(np.c_[np.ones(len(Z)), Z])
    lk = torch.from_numpy(np.log(d["step"] / 1000))
    ta, b = torch.from_numpy(d["turn"]), torch.from_numpy(d["bearing"])
    mask = mask_for(terms, Z.shape[1], len(ENV))
    W0 = torch.zeros(mask.shape, dtype=torch.float64)
    if family == "lognormal":
        W0[0, 0], W0[1, 0] = lk.mean(), torch.log(lk.std())
    else:
        x = torch.exp(lk); m, v = x.mean(), x.var()
        W0[0, 0], W0[1, 0] = torch.log(m * m / v), torch.log(v / m)
    W = W0.requires_grad_(True)
    opt = torch.optim.LBFGS([W], lr=1, max_iter=500, tolerance_grad=1e-10, tolerance_change=1e-13,
                            history_size=50, line_search_fn="strong_wolfe")

    def nll():
        P = X @ (W * mask).T
        if family == "lognormal":
            ll_s = -lk - P[:, 1] - 0.5 * np.log(2 * np.pi) - 0.5 * ((lk - P[:, 0]) / torch.exp(P[:, 1])) ** 2
        else:
            ks, lsc = torch.exp(P[:, 0]), P[:, 1]
            ll_s = (ks - 1) * lk - torch.exp(lk - lsc) - ks * lsc - torch.lgamma(ks)
        zr = P[:, 2] + P[:, 4] * torch.cos(b) + P[:, 5] * torch.sin(b)
        zi = -P[:, 3] + P[:, 4] * torch.sin(b) - P[:, 5] * torch.cos(b)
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
    P = np.c_[np.ones(len(d["z"])), d["z"]] @ W.T
    Z = (P[:, 2] - 1j * P[:, 3]) + (P[:, 4] - 1j * P[:, 5]) * np.exp(1j * d["bearing"])
    out = dict(family=family, kappa=np.abs(Z), mu=-np.angle(Z), bearing=d["bearing"])
    if family == "lognormal":
        out.update(mu_log=P[:, 0] + np.log(1000), sd_log=np.exp(P[:, 1]))
    else:
        out.update(shape=np.exp(P[:, 0]), scale=np.exp(P[:, 1]) * 1000)
    return out


def mean_step(par):
    if par["family"] == "gamma":
        return par["shape"] * par["scale"]
    return np.exp(par["mu_log"] + 0.5 * par["sd_log"] ** 2)


# --------------------------------------------------------------------------- main
def main():
    rng = np.random.default_rng(SEED)
    p = load()
    p["sin_hour"], p["cos_hour"] = np.sin(2 * np.pi * p.local_hour / 24), np.cos(2 * np.pi * p.local_hour / 24)
    p["sin_doy"], p["cos_doy"] = np.sin(2 * np.pi * p.doy / 365.25), np.cos(2 * np.pi * p.doy / 365.25)
    COV = ENV + TIME

    def pack(idx, ref=None):
        q = p.iloc[idx]
        raw = q[COV].values.astype(float)
        if ref is None:
            ref = (raw.mean(0), np.where(raw.std(0) > 1e-9, raw.std(0), 1.0))
        return dict(step=q.step_m.values, turn=q.turn.values, bearing=q.bearing.values,
                    head=q.heading.values, truth=q[["east_m", "north_m"]].values,
                    z=(raw - ref[0]) / ref[1], raw=raw, hour=q.local_hour.values, month=q.month.values,
                    idx=np.asarray(idx)), ref

    fold = p.fold.values
    all_tr = np.where(fold == "train")[0]
    kp = kernel_fit(pack(all_tr)[0])
    print(f"{len(p)} pairs ({(fold == 'train').sum()} train, {(fold == 'validation').sum()} val, "
          f"{(fold == 'test').sum()} test). Kernel: Gamma(shape {kp['shape']:.3f}, scale {kp['scale']:.0f} m), "
          f"von Mises(kappa {kp['kappa']:.3f}, mu {kp['mu']:.3f})")

    groups = [("year_round", np.ones(len(p), bool))] + [(m, p.month.values == i + 1) for i, m in enumerate(MONTHS)]
    test, chosen, grids, fits, samples = {}, [], [], {}, {}
    for gname, mask in groups:
        tr, va, te = (np.where(mask & (fold == f))[0] for f in ["train", "validation", "test"])
        dtr, ref = pack(tr)
        dva, _ = pack(va, ref)
        dte, _ = pack(te, ref)
        pars = {"kernel": kernel_params(kp, dte)}
        for fam in FAMILIES:
            best = None
            for terms in TERMS:
                for lam in (RIDGES if terms.startswith("angle_int") else [0.0]):
                    W = ml_fit(fam, terms, dtr, lam)
                    es = score(ml_params(fam, W, dva), dva, np.random.default_rng(1))[0]["es_2d"].mean()
                    grids.append(dict(model=gname, family=fam, terms=terms, ridge=lam, val_es_2d=es))
                    if best is None or es < best[0]:
                        best = (es, terms, lam, W)
            es, terms, lam, W = best
            pars[fam] = ml_params(fam, W, dte)
            fits[(gname, fam)] = (W, ref, terms)
            chosen.append(dict(model=gname, family=fam, n_train=len(tr), n_val=len(va), n_test=len(te),
                               terms=terms, ridge=lam, val_es_2d=es))
        for mname, par in pars.items():
            sc, (l, h) = score(par, dte, rng)
            test[(gname, mname)] = (te, sc, mean_step(par))
            if gname != "year_round":
                samples[(gname, mname)] = (l, h)
        if gname != "year_round":
            samples[(gname, "truth")] = dte
        print(f"  {gname:10s} " + ", ".join(f"{c['family']}={c['terms']}/{c['ridge']:g}"
                                            for c in chosen if c["model"] == gname), flush=True)

    # monthly models combined over all test pairs
    te_all = test[("year_round", "kernel")][0]
    pos = {q: i for i, q in enumerate(te_all)}
    for mname in ["kernel"] + FAMILIES:
        sc = {k: np.empty(len(te_all)) for k in test[("year_round", mname)][1]}
        ms = np.empty(len(te_all))
        for m in MONTHS:
            te, s, mst = test[(m, mname)]
            ii = [pos[q] for q in te]
            for k in sc:
                sc[k][ii] = s[k]
            ms[ii] = mst
        test[("monthly", mname)] = (te_all, sc, ms)

    def mean_ci(a):
        i = rng.integers(0, len(a), (N_BOOT, len(a)))
        return a.mean(), *np.percentile(a[i].mean(1), [2.5, 97.5])

    def pct_ci(a, b):
        i = rng.integers(0, len(a), (N_BOOT, len(a)))
        imp = 100 * (1 - b[i].mean(1) / a[i].mean(1))
        return 100 * (1 - b.mean() / a.mean()), *np.percentile(imp, [2.5, 97.5])

    rows = []
    for scope in ["year_round", "monthly"] + MONTHS:
        for metric in ["es_2d", "crps_step", "es_dir"]:
            base = test[(scope, "kernel")][1][metric]
            for mname in ["kernel"] + FAMILIES:
                a = test[(scope, mname)][1][metric]
                m_, lo, hi = mean_ci(a)
                imp, ilo, ihi = (0.0, 0.0, 0.0) if mname == "kernel" else pct_ci(base, a)
                rows.append(dict(scope=scope, model=mname, metric=metric, score=m_, score_lo=lo, score_hi=hi,
                                 pct_better_than_kernel=imp, ci_lo=ilo, ci_hi=ihi))
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(RES, "pronghorn_2h_test.csv"), index=False)
    pd.DataFrame(chosen).to_csv(os.path.join(RES, "pronghorn_2h_selected.csv"), index=False)
    grids = pd.DataFrame(grids)
    grids.to_csv(os.path.join(RES, "pronghorn_2h_validation_grid.csv"), index=False)

    print(f"\nTest set: {len(te_all)} pairs. Score (lower is better), % better than kernel [95% CI]")
    for scope in ["year_round", "monthly"]:
        for metric in ["es_2d", "crps_step", "es_dir"]:
            t = res[(res.scope == scope) & (res.metric == metric)].set_index("model")
            print(f"  {scope:10s} {metric:9s} " + "  ".join(
                f"{m}: {t.loc[m, 'score']:.4g}" + ("" if m == "kernel" else
                f" ({t.loc[m, 'pct_better_than_kernel']:+.2f}% [{t.loc[m, 'ci_lo']:+.2f}, {t.loc[m, 'ci_hi']:+.2f}])")
                for m in ["kernel"] + FAMILIES))
    print("\nSelected"); print(pd.DataFrame(chosen).to_string(index=False))

    scores_figure(res)
    model_figure(p, test, fits, grids, kp, pack)
    for fam in FAMILIES:
        f = {}
        for m in MONTHS:
            d = samples[(m, "truth")]
            l, h = samples[(m, fam)]
            f.update({f"{m}_true_km": d["step"] / 1000, f"{m}_true_head": d["head"], f"{m}_cand_km": l / 1000,
                      f"{m}_cand_head": h, f"{m}_P": np.full(l.shape, 1.0 / NS)})
        draw(f, os.path.join(FIG, f"pronghorn_2h_histograms_pred_{fam}.png"),
             f"{NICE[fam]}, monthly, 2000 samples", xmax=3)
    samples_figure(samples, rng)


# --------------------------------------------------------------------------- figures
def scores_figure(res):
    fig = plt.figure(figsize=(22, 12))
    gs = fig.add_gridspec(2, 3)
    combos = [("year_round", "kernel"), ("year_round", "gamma"), ("monthly", "gamma"),
              ("year_round", "lognormal"), ("monthly", "lognormal")]
    labs = ["kernel", "gamma\nyear-\nround", "gamma\nmonthly", "log-\nnormal\nyear-\nround", "log-\nnormal\nmonthly"]
    for k, (metric, ylab, scale) in enumerate([("es_2d", "endpoint energy score (m)", 1),
                                               ("crps_step", "step-length CRPS (m)", 1),
                                               ("es_dir", "direction energy score (rad)", 1)]):
        a = fig.add_subplot(gs[0, k])
        for j, (scope, m) in enumerate(combos):
            r = res[(res.scope == scope) & (res.model == m) & (res.metric == metric)].iloc[0]
            a.errorbar(j, r.score, yerr=[[r.score - r.score_lo], [r.score_hi - r.score]], fmt="o", ms=8,
                       capsize=3, color=COL[m], mfc=COL[m] if scope == "monthly" or m == "kernel" else "white")
        a.set_xticks(range(5)); a.set_xticklabels(labs, fontsize=8)
        a.set_xlim(-0.5, 4.5)
        a.set_ylabel(ylab)
        a.set_title(f"({'abc'[k]}) {ylab.split(' (')[0]}, test set, 95% CI")
    a = fig.add_subplot(gs[1, :])
    x = np.arange(12)
    t = res[(res.metric == "es_2d") & res.scope.isin(MONTHS)]
    for m, off in [("kernel", -0.22), ("gamma", 0.0), ("lognormal", 0.22)]:
        s = t[t.model == m].set_index("scope").loc[MONTHS]
        a.errorbar(x + off, s.score, yerr=[s.score - s.score_lo, s.score_hi - s.score], fmt="o", ms=6,
                   capsize=2, color=COL[m], label=NICE[m] + ("" if m == "kernel" else " (monthly)"))
    a.set_xticks(x); a.set_xticklabels(MONTHS)
    a.set_ylabel("test endpoint energy score (m), 95% CI")
    a.set_title("(d) endpoint energy score by month")
    a.legend(fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "pronghorn_2h_scores.png"), dpi=140)
    plt.close(fig)


def model_figure(p, test, fits, grids, kp, pack):
    fig = plt.figure(figsize=(24, 18))
    gs = fig.add_gridspec(2, 2, hspace=0.75, wspace=0.35)

    # (a) validation tuning, year-round
    a = fig.add_subplot(gs[0, 0])
    g = grids[grids.model == "year_round"]
    for fam, ls in [("gamma", "-"), ("lognormal", "--")]:
        for terms, col in zip(TERMS, ["#9c9c9c", "#f47230", "#008a17", "#257de0"]):
            s = g[(g.family == fam) & (g.terms == terms)]
            xs = range(len(RIDGES)) if len(s) > 1 else [0]
            a.plot(list(xs), s.val_es_2d.values, "o" + ls, color=col, lw=1.8, ms=5,
                   label=f"{fam}, {terms}")
    a.set_xticks(range(len(RIDGES))); a.set_xticklabels([f"{r:g}" for r in RIDGES])
    a.set_xlabel("ridge penalty λ (covariate slopes)"); a.set_ylabel("validation endpoint energy score (m)")
    a.set_title("(a) tuning, year-round models")
    a.legend(fontsize=8, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.15))

    # (b) mean step by month: true vs predicted (monthly models)
    a = fig.add_subplot(gs[0, 1])
    x = np.arange(12)
    te_all, _, _ = test[("monthly", "kernel")]
    q = p.iloc[te_all]
    a.plot(x, q.groupby("month").step_m.mean().loc[range(1, 13)].values, "o-", color=COL["true"], lw=2,
           label="true (test pairs)")
    for m in ["kernel"] + FAMILIES:
        ms = test[("monthly", m)][2]
        a.plot(x, pd.Series(ms).groupby(q.month.values).mean().loc[range(1, 13)].values, "o-", color=COL[m],
               lw=1.8, label=NICE[m] + ("" if m == "kernel" else " (monthly)"))
    a.set_xticks(x); a.set_xticklabels(MONTHS)
    a.set_ylabel("mean 2-hour step (m)")
    a.set_title("(b) mean step by month, test pairs")
    a.legend(fontsize=8, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.08))

    # (c) mean step by hour of day: true vs year-round predictions
    a = fig.add_subplot(gs[1, 0])
    te, _, _ = test[("year_round", "kernel")]
    q = p.iloc[te]
    hb = (q.local_hour.values // 2) * 2
    hrs = np.arange(0, 24, 2)
    a.plot(hrs + 1, pd.Series(q.step_m.values).groupby(hb).mean().reindex(hrs).values, "o-",
           color=COL["true"], lw=2, label="true (test pairs)")
    for m, scope in [("kernel", "year_round"), ("gamma", "year_round"), ("lognormal", "year_round"),
                     ("gamma", "monthly"), ("lognormal", "monthly")]:
        te_s, _, ms = test[(scope, m)]
        qq = p.iloc[te_s]
        hb2 = (qq.local_hour.values // 2) * 2
        if m == "kernel" and scope == "year_round":
            lab = NICE[m]
        elif m == "kernel":
            continue
        else:
            lab = f"{NICE[m]} ({scope.replace('_', '-')})"
        a.plot(hrs + 1, pd.Series(ms).groupby(hb2).mean().reindex(hrs).values,
               "o" + ("-" if scope == "year_round" else ":"), color=COL[m], lw=1.8, label=lab)
    a.set_xticks(range(0, 25, 4))
    a.set_xlabel("local time of day (h, America/Denver), 2-hour windows")
    a.set_ylabel("mean 2-hour step (m)")
    a.set_title("(c) mean step by time of day, test pairs")
    a.legend(fontsize=8, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.15))

    # (d) habitat-dependent step, year-round gamma model: mean step at covariate -1/+1 SD
    a = fig.add_subplot(gs[1, 1])
    W, ref, terms = fits[("year_round", "gamma")]
    rows = []
    for j, nm in enumerate(ENV):
        r = {}
        for zv in [-1, 0, 1]:
            z = np.zeros(W.shape[1] - 1); z[j] = zv
            P = np.r_[1, z] @ W.T
            r[zv] = np.exp(P[0]) * np.exp(P[1]) * 1000
        rows.append((nm, r[-1], r[0], r[1]))
    yi = np.arange(len(rows))
    lo, mid, hi = (np.array([r[k] for r in rows]) for k in (1, 2, 3))
    a.hlines(yi, np.minimum(lo, hi), np.maximum(lo, hi), color="#c3c3c3", lw=3)
    a.scatter(lo, yi, color="#257de0", s=60, zorder=3, label="covariate at x: −1 SD")
    a.scatter(hi, yi, color="#e31c1c", s=60, zorder=3, label="covariate at x: +1 SD")
    a.axvline(mid[0], color="#9c9c9c", ls="--", lw=1, label="all at mean")
    a.set_yticks(yi); a.set_yticklabels([LABEL.get(r[0], r[0]) for r in rows])
    a.set_xlabel("mean 2-hour step (m), other covariates at their mean")
    a.set_title(f"(d) step length vs habitat at x, year-round gamma model ({terms})")
    a.legend(fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.15))
    fig.savefig(os.path.join(FIG, "pronghorn_2h_model.png"), dpi=140, bbox_inches="tight")
    plt.close(fig)


def samples_figure(samples, rng, n_show=1000):
    """Per month: 1000 next locations sampled from the monthly gamma model (a random test
    pair, then one of its 2000 samples) vs the true next locations of all test pairs."""
    fig, axes = plt.subplots(3, 4, figsize=(20, 16))
    sims, trues = {}, {}
    for m in MONTHS:
        l, h = samples[(m, "gamma")]
        d = samples[(m, "truth")]
        i = rng.integers(0, len(l), n_show); j = rng.integers(0, NS, n_show)
        sims[m] = np.c_[l[i, j] * np.sin(h[i, j]), l[i, j] * np.cos(h[i, j])] / 1000
        trues[m] = d["truth"] / 1000
    lim = float(np.ceil(10 * np.percentile(np.abs(np.concatenate([*sims.values(), *trues.values()])), 99)) / 10)
    for a, m in zip(axes.ravel(), MONTHS):
        a.scatter(sims[m][:, 0], sims[m][:, 1], s=6, alpha=0.35, color=COL["gamma"], lw=0,
                  label=f"model samples (n={n_show})")
        a.scatter(trues[m][:, 0], trues[m][:, 1], s=9, color=COL["true"], lw=0,
                  label=f"true next location (n={len(trues[m])})")
        a.scatter([0], [0], marker="+", s=120, color="#f47230", lw=2, zorder=4, label="start")
        a.set_xlim(-lim, lim); a.set_ylim(-lim, lim); a.set_aspect("equal")
        a.axhline(0, color="#e6e6e6", lw=1, zorder=0); a.axvline(0, color="#e6e6e6", lw=1, zorder=0)
        a.set_title(m); a.set_xlabel("east (km)"); a.set_ylabel("north (km)")
    axes[0, 0].legend(fontsize=7, loc="upper left", markerscale=2)
    fig.suptitle("2-hour next location: monthly gamma model (habitat at x) vs truth, test pairs", y=1.0)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "pronghorn_2h_samples.png"), dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    main()
