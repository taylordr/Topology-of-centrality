"""Monthly iSSF with habitat at the start x instead of at the candidate endpoint y.

Same pairs, shuffle and 60/20/20 folds as pronghorn_issf_monthly_cv.py, restricted
to the pairs whose start habitat h(x) is known (a MoveBench 1-day step ends at
x; its observed endpoint gives h(x) at the same place and date: ~93% of pairs).

Two model families, tuned and tested identically (terms x ridge chosen per model
on the validation 2-D energy score):

  habitat at y   logit(y) = b.h(y) + a.m(y) [+ g.(m(y) x h(y))]      (the original iSSF)
  habitat at x   logit(y) = b.h(x) + a.m(y) [+ g.(m(y) x h(x))]

In the second, b.h(x) is the same for every candidate of a step and cancels:
habitat cannot attract the animal. Only the interactions remain, i.e. start
habitat changes the step length / turning / heading distribution
(habitat-dependent movement; Avgar et al. 2016, Prokopenko et al. 2017).

Usage:
    export MOVEBENCH_DATA_ROOT=/path/to/data
    python movement/pronghorn_issf_habitat_at_x.py
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pronghorn_issf_monthly_cv as cv  # noqa: E402
from pronghorn_issf_monthly_cv import (MONTHS, TERMS, INTER, MOVE_NAMES, features, fit,  # noqa: E402
                                       predict, scores, tune, boot_ci, N_BOOT, SEED, FRAC)
from pronghorn_issf_time import LABEL, CAT, STUDY_ID, TIMESCALE  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from movebench import Study  # noqa: E402

OUT = os.path.join(HERE, "results", "pronghorn_habitat_at_x_test.csv")
OUT_SEL = os.path.join(HERE, "results", "pronghorn_habitat_at_x_selected.csv")
OUT_MV = os.path.join(HERE, "results", "pronghorn_habitat_at_x_step_by_habitat.csv")
FIG = os.path.join(os.path.dirname(HERE), "figures", "pronghorn_habitat_at_x.png")
VARIANTS = ["y", "x"]
COL = {"kernel": "#9c9c9c", "y": "#008a17", "x": "#f47230"}
NICE = {"kernel": "movement kernel", "y": "habitat at y (iSSF)", "x": "habitat at x"}


def main():
    rng = np.random.default_rng(SEED)
    study = Study(STUDY_ID, release="1.0.0")
    sel, names = cv.load_pairs(study)
    c = len(names)
    n = len(sel["month"])
    # identical folds to pronghorn_issf_monthly_cv.py
    perm = np.random.default_rng(SEED).permutation(n)
    n_tr, n_va = int(FRAC[0] * n), int(FRAC[1] * n)
    fold = np.empty(n, dtype=object)
    fold[perm[:n_tr]], fold[perm[n_tr:n_tr + n_va]], fold[perm[n_tr + n_va:]] = "train", "validation", "test"
    has = torch.isfinite(sel["env_start"]).all(1).numpy()
    print(f"{has.sum()} of {n} pairs have h(x) ({has.mean():.1%})")

    sel_x = dict(sel)
    hx = torch.nan_to_num(sel["env_start"])
    sel_x["env"] = hx[:, :, None].expand_as(sel["env"]).contiguous()
    data = {"y": sel, "x": sel_x}

    man = json.load(open(os.path.join(study.study_dir, "manifest.json")))
    samp = man["preparation"][TIMESCALE]["sampler"]
    k0, _, s0 = samp["gamma"]["params"]

    groups = [("year_round", np.ones(n, bool))] + [(m, sel["month"] == i + 1) for i, m in enumerate(MONTHS)]
    test, chosen, steprows = {}, [], []
    for gname, mask in groups:
        mask = mask & has
        tr, va, te = (np.where(mask & (fold == f))[0] for f in ["train", "validation", "test"])
        for v in VARIANTS:
            _, best, ref = tune(data[v], tr, va)
            Xtr, _ = features(data[v], tr, ref)
            theta, se = fit(best.terms, Xtr, best.ridge, se=True)
            Xte, _ = features(data[v], te, ref)
            test[(gname, v)] = (te, scores(predict(theta, best.terms, Xte), sel, te))
            if v == "y":
                test[(gname, "kernel")] = (te, scores(predict(None, None, Xte), sel, te))
            chosen.append(dict(model=gname, habitat=v, n_train=len(tr), n_val=len(va), n_test=len(te),
                               terms=best.terms, ridge=best.ridge, val_es_2d=best.val_es_2d))
            if v == "x" and gname == "year_round":
                steprows = step_by_habitat(theta, best.terms, ref, names, k0, s0)
            print(f"  {gname:10s} habitat at {v}: terms={best.terms:9s} ridge={best.ridge:g} "
                  f"val ES {best.val_es_2d:.1f} m")

    # monthly models combined over the test pairs of all months
    te_all = test[("year_round", "kernel")][0]
    pos = {p: i for i, p in enumerate(te_all)}
    for v in ["kernel"] + VARIANTS:
        sc = {k: np.empty(len(te_all)) for k in test[("year_round", v)][1]}
        for m in MONTHS:
            te, s = test[(m, v)]
            for k in sc:
                sc[k][[pos[p] for p in te]] = s[k]
        test[("monthly", v)] = (te_all, sc)

    def mean_ci(a):
        i = rng.integers(0, len(a), (N_BOOT, len(a)))
        return a.mean(), *np.percentile(a[i].mean(1), [2.5, 97.5])

    rows = []
    for scope in ["year_round", "monthly"] + MONTHS:
        for metric in ["es_2d", "crps_step", "es_dir"]:
            base = test[(scope, "kernel")][1][metric]
            for v in ["kernel"] + VARIANTS:
                a = test[(scope, v)][1][metric]
                imp, lo, hi = (0.0, 0.0, 0.0) if v == "kernel" else boot_ci(base, a, rng)
                m_, mlo, mhi = mean_ci(a)
                rows.append(dict(scope=scope, habitat=v, metric=metric, score=m_, score_lo=mlo,
                                 score_hi=mhi, pct_better_than_kernel=imp, ci_lo=lo, ci_hi=hi))
            # paired x vs y
            d = boot_ci(test[(scope, "y")][1][metric], test[(scope, "x")][1][metric], rng)
            rows.append(dict(scope=scope, habitat="x_vs_y", metric=metric,
                             pct_better_than_kernel=d[0], ci_lo=d[1], ci_hi=d[2]))
    res = pd.DataFrame(rows)
    res.to_csv(OUT, index=False)
    pd.DataFrame(chosen).to_csv(OUT_SEL, index=False)
    pd.DataFrame(steprows).to_csv(OUT_MV, index=False)

    print(f"\nTest set: {len(te_all)} pairs. Scores (lower is better), % better than kernel [95% CI]")
    for scope in ["year_round", "monthly"]:
        for metric in ["es_2d", "crps_step", "es_dir"]:
            t = res[(res.scope == scope) & (res.metric == metric)].set_index("habitat")
            s = "  ".join(f"{v}: {t.loc[v, 'score']:.4g}" + ("" if v == "kernel" else
                          f" ({t.loc[v, 'pct_better_than_kernel']:+.2f}% [{t.loc[v, 'ci_lo']:+.2f},"
                          f" {t.loc[v, 'ci_hi']:+.2f}])") for v in ["kernel"] + VARIANTS)
            xv = t.loc["x_vs_y"]
            print(f"  {scope:10s} {metric:9s} {s}   x vs y: {xv.pct_better_than_kernel:+.2f}% "
                  f"[{xv.ci_lo:+.2f}, {xv.ci_hi:+.2f}]")
    print("\nSelected"); print(pd.DataFrame(chosen).to_string(index=False))
    print("\nYear-round habitat-at-x model: mean selection-free step at start habitat -1/+1 SD")
    print(pd.DataFrame(steprows).round(0).to_string(index=False))
    make_figure(res, pd.DataFrame(chosen), pd.DataFrame(steprows), names)
    print(f"\nwrote {FIG}, {OUT}, {OUT_SEL}, {OUT_MV}")


def step_by_habitat(theta, terms, ref, names, k0, s0):
    """Mean step implied (Avgar et al. 2016) when one start covariate is at -1/+1 SD."""
    c = len(names)
    idx = TERMS[terms]
    k = len(idx)
    th = theta.numpy()
    a = np.zeros(6); a[idx] = th[c:c + k]
    G = np.zeros((6, c))
    if INTER[terms]:
        G[idx] = th[c + k:].reshape(k, c)
    sd = ref["mv_sd"].numpy()
    out = []
    for j, nm in enumerate(names):
        r = dict(covariate=nm)
        for z in [-1, 0, 1]:
            raw = (a + G[:, j] * z) / sd
            kk = k0 + raw[1]; ss = 1.0 / (1.0 / s0 - raw[0])
            r[{-1: "minus_1sd_m", 0: "mean_m", 1: "plus_1sd_m"}[z]] = kk * ss
        out.append(r)
    return out


def make_figure(res, chosen, steps, names):
    fig = plt.figure(figsize=(20, 11))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.4, 1])
    x = np.arange(12)

    a = fig.add_subplot(gs[0, 0])
    t = res[(res.metric == "es_2d") & res.scope.isin(MONTHS)]
    for v, off in [("kernel", -0.25), ("y", 0.0), ("x", 0.25)]:
        s = t[t.habitat == v].set_index("scope").loc[MONTHS]
        a.errorbar(x + off, s.score / 1000, yerr=[(s.score - s.score_lo) / 1000, (s.score_hi - s.score) / 1000],
                   fmt="o", ms=5, capsize=2, color=COL[v], label=NICE[v] + (" (monthly)" if v != "kernel" else ""))
    a.set_xticks(x); a.set_xticklabels([m[0] for m in MONTHS])
    a.set_ylabel("test energy score (km), 95% CI")
    a.set_title("(a) test 2-D energy score by month, monthly models")
    a.legend(fontsize=8, loc="upper center")

    sub = gs[0, 1].subgridspec(1, 3, wspace=1.0)
    t = res[res.scope.isin(["year_round", "monthly"])]
    combos = [("year_round", "kernel"), ("year_round", "y"), ("monthly", "y"), ("year_round", "x"), ("monthly", "x")]
    labs = ["K", "y\nyr", "y\nmo", "x\nyr", "x\nmo"]
    for k, (metric, ylab, scale) in enumerate([("es_2d", "endpoint\n(km)", 1000),
                                               ("crps_step", "step length\n(km)", 1000),
                                               ("es_dir", "direction\n(rad)", 1)]):
        a = fig.add_subplot(sub[0, k])
        for j, (scope, v) in enumerate(combos):
            r = t[(t.scope == scope) & (t.habitat == v) & (t.metric == metric)].iloc[0]
            a.errorbar(j, r.score / scale, yerr=[[(r.score - r.score_lo) / scale], [(r.score_hi - r.score) / scale]],
                       fmt="o", ms=7, capsize=3, color=COL[v], mfc=COL[v] if scope == "monthly" or v == "kernel" else "white")
        a.set_xticks(range(5)); a.set_xticklabels(labs, fontsize=7)
        a.set_xlim(-0.6, 4.6)
        a.yaxis.set_major_locator(plt.MaxNLocator(4))
        a.set_title(ylab, fontsize=8)
    fig.text(0.8, 0.955, "(b) test scores, all months", ha="center", fontsize=12)
    fig.text(0.8, 0.505, "K kernel; y / x habitat at y / x; yr year-round, mo monthly (filled)",
             ha="center", fontsize=8)

    a = fig.add_subplot(gs[1, 0])
    t = res[(res.metric == "es_2d") & (res.habitat != "x_vs_y") & res.scope.isin(MONTHS)]
    for v, off in [("y", -0.15), ("x", 0.15)]:
        s = t[t.habitat == v].set_index("scope").loc[MONTHS]
        a.errorbar(x + off, s.pct_better_than_kernel, yerr=[s.pct_better_than_kernel - s.ci_lo,
                   s.ci_hi - s.pct_better_than_kernel], fmt="o", ms=5, capsize=2, color=COL[v], label=NICE[v])
    a.axhline(0, color="#9c9c9c", lw=1)
    a.set_xticks(x); a.set_xticklabels([m[0] for m in MONTHS])
    a.set_ylabel("endpoint energy score, % better than kernel")
    a.set_title("(c) improvement over the movement kernel by month (paired, 95% CI)")
    a.legend(fontsize=8)

    a = fig.add_subplot(gs[1, 1])
    yi = np.arange(len(steps))
    a.hlines(yi, steps.minus_1sd_m / 1000, steps.plus_1sd_m / 1000, color="#c3c3c3", lw=3)
    a.scatter(steps.minus_1sd_m / 1000, yi, color="#257de0", s=50, zorder=3, label="covariate at x: −1 SD")
    a.scatter(steps.plus_1sd_m / 1000, yi, color="#e31c1c", s=50, zorder=3, label="covariate at x: +1 SD")
    a.axvline(steps.mean_m.iloc[0] / 1000, color="#9c9c9c", ls="--", lw=1, label="all at mean")
    a.set_yticks(yi); a.set_yticklabels([LABEL.get(v, v) for v in steps.covariate])
    a.set_xlabel("mean selection-free daily step (km)")
    yr = chosen[(chosen.model == "year_round") & (chosen.habitat == "x")].iloc[0]
    a.set_title(f"(d) habitat-dependent step length, year-round habitat-at-x model ({yr.terms})")
    a.legend(fontsize=8, loc="lower right")

    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(FIG, dpi=150)


if __name__ == "__main__":
    main()
