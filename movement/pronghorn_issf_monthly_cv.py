"""Monthly iSSF for pronghorn with a shuffled 60/20/20 train/validation/test split.

Data: MoveBench ``aikens2024_pronghorn`` 1-day steps (all three official
splits pooled), each with MoveBench's 100 stored candidate endpoints and their
covariates (NDVI, NDSI, elevation, slope, distance to water, human impact).

Pairs. Each pair is (previous location, location ~1 day later), i.e. a MoveBench
1-day step. MoveBench steps overlap (almost every fix starts a step), so pairs
are chosen greedily in time order within each individual, keeping a step only
if neither its start nor its end fix is already used. Every fix is then in at
most one pair, giving roughly half as many pairs as fixes.

Split. Pairs are shuffled (seed 0) and partitioned 60/20/20 into train,
validation and test, across all individuals and both years.

Models. One iSSF per calendar month (month of the pair's start), plus one
year-round model for comparison, fitted by conditional-logistic maximum
likelihood with an L2 (ridge) penalty. Hyperparameters, chosen per model by
the validation 2-D energy score (MoveBench's definition, lower is better):
    terms   "move"        habitat + [l, log l, cos turn]
            "angle"       + [sin turn, cos heading, sin heading]
            "angle_int"   + habitat x movement interactions
    ridge   lambda in RIDGES (penalty on the mean negative log-likelihood)
The selected model, fitted on train only, is scored once on test.

Test scores (lower is better): 2-D energy score (m), step-length CRPS (m),
direction energy score with circular distance (rad), and the improvement over
the movement kernel alone with paired bootstrap 95% intervals.

Usage:
    export MOVEBENCH_DATA_ROOT=/path/to/data
    python movement/pronghorn_issf_monthly_cv.py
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

from movebench import Study  # noqa: E402
from movebench.bench.evaluation.energy import energy_score_discrete  # noqa: E402
from pronghorn_issf_time import (load_split, short_name, energy_1d, lin, circ,  # noqa: E402
                                 STUDY_ID, TIMESCALE, LABEL, CAT)

SPLITS = ["train", "test_temporal", "test_individual"]   # MoveBench splits, pooled
FRAC = (0.6, 0.2, 0.2)
SEED = 0
RIDGES = [0.0, 1e-4, 1e-3, 1e-2, 3e-2, 1e-1]
TERMS = {"move": [0, 1, 2], "angle": [0, 1, 2, 3, 4, 5], "angle_int": [0, 1, 2, 3, 4, 5]}
INTER = {"move": False, "angle": False, "angle_int": True}
MOVE_NAMES = ["l", "log_l", "cos_turn", "sin_turn", "cos_head", "sin_head"]
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
N_BOOT = 2000
OUT_DIR = os.path.join(HERE, "results")
FIG = os.path.join(os.path.dirname(HERE), "figures", "pronghorn_issf_monthly_cv.png")
COL = {"kernel": "#9c9c9c", "year_round": "#257de0", "monthly": "#008a17"}


# ---------------------------------------------------------------------------
def load_pairs(study):
    """Pool MoveBench's 1-day steps and select non-overlapping pairs."""
    parts = [load_split(study, s) for s in SPLITS]
    names = [short_name(b) for b in parts[0]["band_ids"]]
    cat = lambda k: torch.cat([p[k] for p in parts])
    d = {k: cat(k) for k in ["env", "candidate_xy_m", "truth_xy_m", "point_id_start",
                             "step_length_m", "turn_angle_rad", "heading", "timestamp_ns"]}
    steps = pd.read_csv(study.study_dir / f"steps-{TIMESCALE}.csv",
                        usecols=["point_id_start", "point_id_end", "individual-local-identifier"])
    steps = steps.set_index("point_id_start").loc[d["point_id_start"].numpy()]
    n_points = len(pd.read_csv(study.trajectories_path, usecols=["point_id"]))

    meta = pd.DataFrame({"row": np.arange(len(steps)),
                         "start": steps.index.values,
                         "end": steps["point_id_end"].values,
                         "ind": steps["individual-local-identifier"].astype(str).values,
                         "t": d["timestamp_ns"].numpy()})
    used, keep = set(), []
    for _, g in meta.sort_values(["ind", "t"]).groupby("ind", sort=False):
        for r, s, e in zip(g["row"].values, g["start"].values, g["end"].values):
            if s not in used and e not in used:
                keep.append(r); used.add(s); used.add(e)
    keep = np.array(sorted(keep))
    sel = {k: v[keep] for k, v in d.items()}
    sel["ind"] = meta["ind"].values[keep]
    sel["month"] = pd.to_datetime(sel["timestamp_ns"].numpy(), unit="ns", utc=True).month.values
    print(f"{n_points} GPS fixes; {len(meta)} MoveBench 1-day steps; "
          f"{len(keep)} non-overlapping pairs ({len(keep)/n_points:.2f} per fix)")
    return sel, names


def features(sel, idx, ref=None):
    """Standardized env [B,C,P] and movement [B,6,P]; statistics from ref (train)."""
    env = sel["env"][idx].double()
    sl = sel["step_length_m"][idx].double()
    ta = sel["turn_angle_rad"][idx].double()
    h = sel["heading"][idx].double()
    mv = torch.stack([sl, torch.log(sl.clamp(min=1.0)), torch.cos(ta), torch.sin(ta),
                      torch.cos(h), torch.sin(h)], 1)
    if ref is None:
        ref = dict(env_mu=env.mean((0, 2)), env_sd=env.std((0, 2)),
                   mv_mu=mv.mean((0, 2)), mv_sd=mv.std((0, 2)))
    env = (env - ref["env_mu"].view(1, -1, 1)) / ref["env_sd"].view(1, -1, 1)
    mv = (mv - ref["mv_mu"].view(1, -1, 1)) / ref["mv_sd"].view(1, -1, 1)
    return (env, mv), ref


# ---------------------------------------------------------------------------
def n_params(terms, c):
    k = len(TERMS[terms])
    return c + k + INTER[terms] * k * c


def logits(theta, terms, env, mv):
    c = env.shape[1]
    idx = TERMS[terms]
    k = len(idx)
    m = mv[:, idx, :]
    out = torch.einsum("e,bep->bp", theta[:c], env) + torch.einsum("m,bmp->bp", theta[c:c + k], m)
    if INTER[terms]:
        out = out + torch.einsum("me,bmp,bep->bp", theta[c + k:].reshape(k, c), m, env)
    return out


def nll_sum(theta, terms, X):
    lg = logits(theta, terms, *X)
    return -(lg[:, -1] - torch.logsumexp(lg, 1)).sum()


def fit(terms, X, lam, se=False):
    n, c = X[0].shape[0], X[0].shape[1]
    theta = torch.zeros(n_params(terms, c), dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([theta], lr=1, max_iter=500, tolerance_grad=1e-9,
                            tolerance_change=1e-12, history_size=50,
                            line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = nll_sum(theta, terms, X) / n + lam * (theta ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    theta = theta.detach()
    if not se:
        return theta, None
    H = torch.autograd.functional.hessian(lambda t: nll_sum(t, terms, X), theta)
    H = H + 2 * lam * n * torch.eye(len(theta), dtype=H.dtype)
    return theta, torch.sqrt(torch.clamp(torch.diag(torch.linalg.inv(H)), min=0))


def predict(theta, terms, X):
    """Forecast distribution over the 100 candidates (observed endpoint excluded)."""
    if theta is None:  # movement kernel: uniform over MoveBench's candidates
        return np.full((X[0].shape[0], X[0].shape[2] - 1), 1.0 / (X[0].shape[2] - 1))
    return torch.softmax(logits(theta, terms, *X)[:, :-1], 1).numpy()


def energy_2d(P, xy, truth, chunk=1024):
    """MoveBench's discrete energy score, vectorized: E|X-y| - 1/2 E|X-X'| (m)."""
    out = np.empty(len(P))
    for s in range(0, len(P), chunk):
        p, x, y = P[s:s + chunk], xy[s:s + chunk], truth[s:s + chunk]
        t1 = (p * np.linalg.norm(x - y[:, None, :], axis=2)).sum(1)
        dxx = np.linalg.norm(x[:, :, None, :] - x[:, None, :, :], axis=3)
        out[s:s + chunk] = t1 - 0.5 * np.einsum("bi,bij,bj->b", p, dxx, p)
    return out


def scores(P, sel, idx):
    xy = sel["candidate_xy_m"][idx][:, :-1].double().numpy()
    truth = sel["truth_xy_m"][idx].double().numpy()
    sl = sel["step_length_m"][idx].double().numpy()
    hh = sel["heading"][idx].double().numpy()
    return dict(es_2d=energy_2d(P, xy, truth),
                crps_step=energy_1d(sl[:, :-1], P, sl[:, -1], lin),
                es_dir=energy_1d(hh[:, :-1], P, hh[:, -1], circ))


def tune(sel, tr, va):
    """Grid over terms x ridge on validation 2-D energy score."""
    Xtr, ref = features(sel, tr)
    Xva, _ = features(sel, va, ref)
    xy = sel["candidate_xy_m"][va][:, :-1].double().numpy()
    truth = sel["truth_xy_m"][va].double().numpy()
    grid = []
    for terms in TERMS:
        for lam in RIDGES:
            theta, _ = fit(terms, Xtr, lam)
            es = energy_2d(predict(theta, terms, Xva), xy, truth).mean()
            nll = float(nll_sum(theta, terms, Xva) / len(va))
            grid.append(dict(terms=terms, ridge=lam, val_es_2d=es, val_nll=nll))
    grid = pd.DataFrame(grid)
    best = grid.loc[grid.val_es_2d.idxmin()]
    return grid, best, ref


def boot_ci(a, b, rng):
    """Paired bootstrap 95% CI of % improvement of b over a (lower is better)."""
    n = len(a)
    i = rng.integers(0, n, (N_BOOT, n))
    imp = 100 * (1 - b[i].mean(1) / a[i].mean(1))
    return 100 * (1 - b.mean() / a.mean()), *np.percentile(imp, [2.5, 97.5])


# ---------------------------------------------------------------------------
def main():
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    os.makedirs(OUT_DIR, exist_ok=True)
    study = Study(STUDY_ID, release="1.0.0")
    sel, names = load_pairs(study)
    c = len(names)

    # check the vectorized energy score against MoveBench's implementation
    P = np.full((5, 100), 0.01); P[:, 0] += 0.2; P /= P.sum(1, keepdims=True)
    xy = sel["candidate_xy_m"][:5, :-1].double().numpy(); tr_xy = sel["truth_xy_m"][:5].double().numpy()
    ref = [energy_score_discrete({"coords_m": xy[i], "probs": P[i]}, tr_xy[i]) for i in range(5)]
    assert np.allclose(ref, energy_2d(P, xy, tr_xy), rtol=1e-9), "energy score mismatch"

    n = len(sel["month"])
    perm = rng.permutation(n)
    n_tr, n_va = int(FRAC[0] * n), int(FRAC[1] * n)
    fold = np.empty(n, dtype=object)
    fold[perm[:n_tr]], fold[perm[n_tr:n_tr + n_va]], fold[perm[n_tr + n_va:]] = "train", "validation", "test"
    pd.DataFrame({"point_id_start": sel["point_id_start"].numpy(), "individual": sel["ind"],
                  "month": sel["month"], "fold": fold}).to_csv(
        os.path.join(OUT_DIR, "pronghorn_monthly_cv_folds.csv"), index=False)
    print(pd.crosstab(sel["month"], fold).rename(index=dict(enumerate(MONTHS, 1)))
          .T.to_string())

    man = json.load(open(os.path.join(study.study_dir, "manifest.json")))
    samp = man["preparation"][TIMESCALE]["sampler"]
    k0, _, s0 = samp["gamma"]["params"]
    kappa0, mu0, _ = samp["vonmises"]["params"]

    groups = [("year_round", np.ones(n, bool))] + [(m, sel["month"] == i + 1) for i, m in enumerate(MONTHS)]
    grids, chosen, coef_rows, mv_rows = [], [], [], []
    test_scores = {}
    for gname, mask in groups:
        tr = np.where(mask & (fold == "train"))[0]
        va = np.where(mask & (fold == "validation"))[0]
        te = np.where(mask & (fold == "test"))[0]
        grid, best, ref = tune(sel, tr, va)
        grid.insert(0, "model", gname); grids.append(grid)
        Xtr, _ = features(sel, tr, ref)
        theta, se = fit(best.terms, Xtr, best.ridge, se=True)
        Xte, _ = features(sel, te, ref)
        sc_k = scores(predict(None, None, Xte), sel, te)
        sc_m = scores(predict(theta, best.terms, Xte), sel, te)
        test_scores[gname] = (te, sc_k, sc_m, theta, best.terms, ref)
        chosen.append(dict(model=gname, n_train=len(tr), n_val=len(va), n_test=len(te),
                           terms=best.terms, ridge=best.ridge, val_es_2d=best.val_es_2d))
        idx = TERMS[best.terms]
        labs = [f"env:{x}" for x in names] + [f"move:{MOVE_NAMES[i]}" for i in idx]
        if INTER[best.terms]:
            labs += [f"{MOVE_NAMES[i]}x{x}" for i in idx for x in names]
        for lab, b, e in zip(labs, theta.numpy(), se.numpy()):
            coef_rows.append(dict(model=gname, term=lab, coef=b, se=e))
        # selection-free movement at mean habitat (Avgar et al. 2016), raw-scale coefficients
        full = np.zeros(6); full[idx] = theta.numpy()[c:c + len(idx)]
        raw = full / ref["mv_sd"].numpy()
        k = k0 + raw[1]; s = 1.0 / (1.0 / s0 - raw[0])
        z = kappa0 * np.exp(1j * mu0) + raw[2] + 1j * raw[3]
        mv_rows.append(dict(model=gname, mean_step_m=k * s, turn_kappa=abs(z),
                            turn_mu_deg=np.degrees(np.angle(z)),
                            head_strength=np.hypot(raw[4], raw[5]),
                            head_dir_deg=np.degrees(np.arctan2(raw[5], raw[4])) % 360))
        print(f"  {gname:10s} train {len(tr):5d} val {len(va):4d} test {len(te):4d}  "
              f"selected terms={best.terms:9s} ridge={best.ridge:g}")

    grids = pd.concat(grids); chosen = pd.DataFrame(chosen)
    coef = pd.DataFrame(coef_rows); mv = pd.DataFrame(mv_rows)
    grids.to_csv(os.path.join(OUT_DIR, "pronghorn_monthly_cv_validation_grid.csv"), index=False)
    chosen.to_csv(os.path.join(OUT_DIR, "pronghorn_monthly_cv_selected.csv"), index=False)
    coef.to_csv(os.path.join(OUT_DIR, "pronghorn_monthly_cv_coefficients.csv"), index=False)
    mv.to_csv(os.path.join(OUT_DIR, "pronghorn_monthly_cv_movement.csv"), index=False)

    # ---- test results --------------------------------------------------------------
    # monthly models combined: each test pair scored by its own month's model
    te_all, sc_yr_k, sc_yr = test_scores["year_round"][:3]
    order = {p: i for i, p in enumerate(te_all)}
    sc_mo = {k: np.empty(len(te_all)) for k in sc_yr}
    for m in MONTHS:
        te, _, sc_m = test_scores[m][:3]
        for k in sc_mo:
            sc_mo[k][[order[p] for p in te]] = sc_m[k]
    rows = []
    for metric in ["es_2d", "crps_step", "es_dir"]:
        for mname, sc in [("kernel", sc_yr_k), ("year_round", sc_yr), ("monthly", sc_mo)]:
            imp, lo, hi = boot_ci(sc_yr_k[metric], sc[metric], rng) if mname != "kernel" else (0, 0, 0)
            rows.append(dict(scope="all months", model=mname, metric=metric,
                             score=sc[metric].mean(), pct_better_than_kernel=imp, ci_lo=lo, ci_hi=hi))
    for m in MONTHS:
        te, sk, sm = test_scores[m][:3]
        yr = np.array([order[p] for p in te])
        for metric in ["es_2d", "crps_step", "es_dir"]:
            for mname, sc in [("year_round", {k: v[yr] for k, v in sc_yr.items()}), ("monthly", sm)]:
                imp, lo, hi = boot_ci(sk[metric], sc[metric], rng)
                rows.append(dict(scope=m, model=mname, metric=metric, score=sc[metric].mean(),
                                 pct_better_than_kernel=imp, ci_lo=lo, ci_hi=hi))
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(OUT_DIR, "pronghorn_monthly_cv_test.csv"), index=False)
    print(f"\nTest set ({len(te_all)} pairs): scores (lower is better) and % better than kernel [95% CI]")
    t = res[res.scope == "all months"]
    for _, r in t.iterrows():
        ci = "" if r.model == "kernel" else f"  {r.pct_better_than_kernel:+.2f}% [{r.ci_lo:+.2f}, {r.ci_hi:+.2f}]"
        print(f"  {r.metric:10s} {r.model:11s} {r.score:10.4f}{ci}")
    print("\nSelected hyperparameters"); print(chosen.to_string(index=False))
    print("\nSelection-free movement by month (mean habitat)")
    print(mv.round(3).to_string(index=False))

    make_figure(res, coef, mv, chosen, grids, names)
    print(f"\nwrote {FIG} and CSVs in {OUT_DIR}")


# ---------------------------------------------------------------------------
def make_figure(res, coef, mv, chosen, grids, names):
    fig, ax = plt.subplots(2, 3, figsize=(22, 13))
    x = np.arange(12)

    # (a) validation curve, year-round model
    a = ax[0, 0]
    g = grids[grids.model == "year_round"]
    for terms, col in zip(TERMS, ["#257de0", "#f47230", "#008a17"]):
        s = g[g.terms == terms]
        a.plot(range(len(RIDGES)), s.val_es_2d, "o-", color=col, lw=2, label=terms)
    a.set_xticks(range(len(RIDGES))); a.set_xticklabels([f"{r:g}" for r in RIDGES])
    a.set_xlabel("ridge penalty λ"); a.set_ylabel("validation energy score (m)")
    a.set_title("(a) tuning, year-round model")
    a.legend(fontsize=7, title="terms", title_fontsize=7)

    # (b) monthly habitat selection
    a = ax[0, 1]
    for i, nme in enumerate(names):
        r = coef[(coef.term == f"env:{nme}") & coef.model.isin(MONTHS)].set_index("model").loc[MONTHS]
        a.errorbar(x + (i - 2.5) * 0.11, r.coef, yerr=1.96 * r.se, fmt="o", ms=4, lw=1.2,
                   color=CAT[i], label=LABEL.get(nme, nme))
    a.axhline(0, color="#9c9c9c", lw=1)
    a.set_xticks(x); a.set_xticklabels([m[0] for m in MONTHS])
    a.set_ylabel("selection (log-RSS per SD), 95% CI")
    a.set_title("(b) habitat selection by month")
    a.legend(fontsize=7, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.1))

    # (c) monthly step length
    a = ax[0, 2]
    r = mv.set_index("model").loc[MONTHS]
    yr = mv.set_index("model").loc["year_round"]
    a.plot(x, r.mean_step_m / 1000, "o-", color=COL["monthly"], lw=2, label="monthly model")
    a.axhline(yr.mean_step_m / 1000, color=COL["year_round"], ls="--", lw=1.5, label="year-round model")
    a.set_xticks(x); a.set_xticklabels([m[0] for m in MONTHS])
    a.set_ylabel("mean selection-free daily step (km)")
    a.set_title("(c) step length by month")
    a.legend(fontsize=7)

    # (d) monthly preferred heading
    a = ax[1, 0]
    st = r.head_strength.values; ang = np.radians(r.head_dir_deg.values)
    # angles="uv": arrow direction is the compass heading whatever the axis scaling
    a.quiver(x, np.zeros(12), st * np.sin(ang), st * np.cos(ang), angles="uv",
             scale_units="inches", scale=max(st.max(), 1e-9) / 0.55, pivot="middle",
             color=COL["monthly"], width=0.008)
    a.set_xlim(-0.7, 11.7); a.set_ylim(-1, 1); a.set_yticks([])
    a.set_xticks(x); a.set_xticklabels([m[0] for m in MONTHS])
    a.set_title("(d) preferred heading by month")
    a.text(0.01, 0.98, f"up = north; length = strength (max {st.max():.2f});\n"
           "no arrow: month's selected model has no angle terms",
           transform=a.transAxes, va="top", fontsize=7)

    # (e) test improvement by month
    a = ax[1, 1]
    t = res[(res.metric == "es_2d") & res.scope.isin(MONTHS)]
    for j, (mname, off) in enumerate([("year_round", -0.18), ("monthly", 0.18)]):
        s = t[t.model == mname].set_index("scope").loc[MONTHS]
        a.errorbar(x + off, s.pct_better_than_kernel,
                   yerr=[s.pct_better_than_kernel - s.ci_lo, s.ci_hi - s.pct_better_than_kernel],
                   fmt="o", ms=5, capsize=2, color=COL[mname],
                   label={"year_round": "year-round model", "monthly": "monthly models"}[mname])
    a.axhline(0, color="#9c9c9c", lw=1)
    a.set_xticks(x); a.set_xticklabels([m[0] for m in MONTHS])
    a.set_ylabel("% better than kernel (test), 95% CI")
    a.set_title("(e) test 2-D energy score by month")
    a.legend(fontsize=7, loc="upper left")

    # (f) overall test improvement
    a = ax[1, 2]
    t = res[(res.scope == "all months") & (res.model != "kernel")]
    metrics = ["es_2d", "crps_step", "es_dir"]
    for j, (mname, off) in enumerate([("year_round", -0.18), ("monthly", 0.18)]):
        s = t[t.model == mname].set_index("metric").loc[metrics]
        a.bar(np.arange(3) + off, s.pct_better_than_kernel, width=0.34, color=COL[mname],
              label={"year_round": "year-round model", "monthly": "monthly models"}[mname])
        a.errorbar(np.arange(3) + off, s.pct_better_than_kernel,
                   yerr=[s.pct_better_than_kernel - s.ci_lo, s.ci_hi - s.pct_better_than_kernel],
                   fmt="none", ecolor="#191919", capsize=3, lw=1.2)
    a.axhline(0, color="#9c9c9c", lw=1)
    a.set_xticks(range(3)); a.set_xticklabels(["endpoint\n(2-D)", "step\nlength", "direction"])
    a.set_ylabel("% better than kernel (test), 95% CI")
    a.set_title("(f) test scores, all months")
    a.legend(fontsize=7, loc="upper left")

    fig.tight_layout()
    fig.savefig(FIG, dpi=150)


if __name__ == "__main__":
    main()
