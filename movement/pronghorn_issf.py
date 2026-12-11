"""Integrated step selection analysis (iSSA) of pronghorn, 1-day forecasts.

Data: MoveBench (https://github.com/justinkay/movebench) study
``aikens2024_pronghorn`` (Aikens et al., Wyoming; 6 individuals), 1-day steps.
Each observed step comes with 100 candidate (available) steps drawn by
MoveBench from tentative distributions fitted to the training steps:
step length ~ Gamma(k0, s0), turning angle ~ von Mises(mu0, kappa0).

Method: T. Avgar, J. R. Potts, M. A. Lewis and M. S. Boyce (2016), Integrated
step selection analysis, Methods Ecol. Evol. 7:619-630. Conditional logistic
regression (one stratum per observed step) of

    log w = b_env . env(end) + b_move . [l, log l, cos(turn)]
            + sum_{m,e} b_{m,e} move_m env_e(end)

which is MoveBench's ``LinearStepSelect`` model, fitted here by exact maximum
likelihood (L-BFGS) rather than SGD, so that standard errors are available.
Four nested models are compared:

    kernel     tentative movement kernel only (all coefficients 0)
    move       movement terms only (a correlated random walk)
    habitat    habitat terms only (a traditional SSA)
    issf       habitat + movement terms (Avgar et al. 2016)
    issf_int   issf + habitat x movement interactions (= LinearStepSelect)

Selection-free movement parameters (Avgar et al. 2016, Table 1), at mean habitat:
    k   = k0 + b_log(l)
    1/s = 1/s0 - b_l
    von Mises: kappa e^{i mu} = kappa0 e^{i mu0} + b_cos(turn)

Forecasts: the one-day-ahead predictive distribution is the softmax of log w
over the 100 candidates (the observed endpoint excluded), scored with
MoveBench's energy score on the test_temporal and test_individual splits.
A posterior predictive simulation draws one endpoint per step from it.

Usage:
    export MOVEBENCH_DATA_ROOT=/path/to/data
    movebench download points --studies aikens2024_pronghorn --timescales 1d \
        --layers ndvi ndsi dem slope dist_water hii
    python movement/pronghorn_issf.py
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import figstyle  # noqa: E402,F401
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from movebench import Study  # noqa: E402
from movebench.geometry import LOCAL_GEOMETRY  # noqa: E402
from movebench.models.ssf import LinearStepSelect  # noqa: E402

STUDY_ID = "aikens2024_pronghorn"
TIMESCALE = "1d"
LAYERS = ["ndvi", "ndsi", "dem", "slope", "dist_water", "hii"]
SPLITS = ["train", "test_temporal", "test_individual"]
MOVE_NAMES = ["l", "log_l", "cos_turn"]
RIDGE = 1e-4
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
FIG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "figures", "pronghorn_issf_1d.png")

# reference categorical palette (fixed order) and sequential blue
C = {"kernel": "#9c9c9c", "move": "#257de0", "habitat": "#f47230",
     "issf": "#00b894", "issf_int": "#008a17", "observed": "#191919"}
SEQ = ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]

LABEL = {"ndvi": "NDVI (green-up)", "ndsi": "NDSI (snow)", "elevation": "elevation",
         "slope": "slope", "dist_water": "distance to water",
         "hii": "human impact"}


# ---------------------------------------------------------------------------
def load_split(study, split):
    """All 1-day steps of a split, observed endpoint last (index P-1)."""
    loader = study.step_candidate_loader(TIMESCALE, layers=LAYERS, split=split,
                                         batch_size=4096, shuffle=False)
    keys = ["env", "valid", "move", "candidate_xy_m", "truth_xy_m",
            "point_id_start"]
    parts = {k: [] for k in keys}
    for b in loader:
        for k in keys:
            parts[k].append(b[k])
    d = {k: torch.cat(v) for k, v in parts.items()}
    bad = ~d["valid"] | ~torch.isfinite(d["env"])
    d["frac_invalid"] = float(bad.float().mean())
    d["env"] = torch.where(bad, torch.zeros_like(d["env"]), d["env"])
    ds = loader.dataset
    d["band_ids"] = list(ds.band_ids)
    d["move_stats"] = dict(ds._movement_stats)
    d["env_mean"], d["env_std"] = ds._mean.clone(), ds._std.clone()
    return d


def short_name(band_id):
    layer, _, band = band_id.partition(".")
    name = {"landsat_ndvi": "ndvi", "landsat_ndsi": "ndsi", "dem": "elevation"}.get(layer, layer)
    return name


# ---------------------------------------------------------------------------
class Spec:
    """Which LinearStepSelect parameter blocks are free in a model."""

    def __init__(self, name, env, move, inter):
        self.name, self.env, self.move, self.inter = name, env, move, inter


SPECS = [Spec("kernel", False, False, False), Spec("move", False, True, False),
         Spec("habitat", True, False, False), Spec("issf", True, True, False),
         Spec("issf_int", True, True, True)]


def unpack(theta, spec, c):
    i = 0
    w_env = torch.zeros(c, dtype=theta.dtype)
    w_move = torch.zeros(3, dtype=theta.dtype)
    w_me = torch.zeros(3, c, dtype=theta.dtype)
    if spec.env:
        w_env = theta[i:i + c]; i += c
    if spec.move:
        w_move = theta[i:i + 3]; i += 3
    if spec.inter:
        w_me = theta[i:i + 3 * c].reshape(3, c); i += 3 * c
    return w_env, w_move, w_me


def n_params(spec, c):
    return c * spec.env + 3 * spec.move + 3 * c * spec.inter


def logits_fn(theta, spec, env, move):
    c = env.shape[1]
    w_env, w_move, w_me = unpack(theta, spec, c)
    out = torch.einsum("e,bep->bp", w_env, env)
    out = out + torch.einsum("m,bmp->bp", w_move, move)
    out = out + torch.einsum("me,bmp,bep->bp", w_me, move, env)
    return out


def nll_sum(theta, spec, env, move):
    lg = logits_fn(theta, spec, env, move)
    return -(lg[:, -1] - torch.logsumexp(lg, dim=1)).sum()


def fit(spec, d):
    env, move = d["env"].double(), d["move"].double()
    n, c = env.shape[0], env.shape[1]
    p = n_params(spec, c)
    if p == 0:
        return torch.zeros(0, dtype=torch.float64), torch.zeros(0, dtype=torch.float64)
    theta = torch.zeros(p, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([theta], lr=1, max_iter=500, tolerance_grad=1e-10,
                            tolerance_change=1e-12, history_size=50,
                            line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = nll_sum(theta, spec, env, move) / n + RIDGE * (theta ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    theta = theta.detach()
    H = torch.autograd.functional.hessian(
        lambda t: nll_sum(t, spec, env, move), theta)
    se = torch.sqrt(torch.diag(torch.linalg.inv(H)))
    return theta, se


def to_linear_step_select(theta, spec, c):
    """Load fitted coefficients into MoveBench's LinearStepSelect."""
    m = LinearStepSelect(c_env=c)
    w_env, w_move, w_me = unpack(theta.float(), spec, c)
    with torch.no_grad():
        m.w_env.copy_(w_env); m.w_move.copy_(w_move); m.w_move_env.copy_(w_me)
        m.bias.zero_()
    return m.eval()


# ---------------------------------------------------------------------------
def movement_params(b_move_std, stats, k0, s0, kappa0, mu0):
    """Avgar et al. (2016) update of the tentative kernel from standardized
    movement coefficients (MoveBench standardizes l, log l, cos turn)."""
    b_l = b_move_std[0] / stats["sl_std"]
    b_logl = b_move_std[1] / stats["log_sl_std"]
    b_cos = b_move_std[2] / stats["cos_ta_std"]
    k = k0 + b_logl
    s = 1.0 / (1.0 / s0 - b_l)
    z = kappa0 * np.exp(1j * mu0) + b_cos
    return dict(shape=k, scale=s, mean_step_m=k * s, kappa=abs(z),
                mu=float(np.angle(z)))


# ---------------------------------------------------------------------------
def main():
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    os.makedirs(OUT_DIR, exist_ok=True)
    study = Study(STUDY_ID, release="1.0.0")
    man = json.load(open(os.path.join(study.study_dir, "manifest.json")))
    samp = man["preparation"][TIMESCALE]["sampler"]
    k0, _, s0 = samp["gamma"]["params"]
    kappa0, mu0, _ = samp["vonmises"]["params"]       # scipy order: kappa, loc, scale
    print(f"{STUDY_ID}, {TIMESCALE} steps; tentative kernel Gamma(k={k0:.3f}, "
          f"s={s0:.0f} m) [mean {k0*s0:.0f} m], von Mises(kappa={kappa0:.3f}, "
          f"mu={mu0:.2f})")

    data = {s: load_split(study, s) for s in SPLITS}
    tr = data["train"]
    names = [short_name(b) for b in tr["band_ids"]]
    c = len(names)
    for s in SPLITS:
        print(f"  {s:16s} {len(data[s]['env']):6d} steps x "
              f"{data[s]['env'].shape[2]} points, invalid covariate values "
              f"{100*data[s]['frac_invalid']:.2f}%")
    print("  covariates:", ", ".join(f"{n} [{b}]" for n, b in zip(names, tr["band_ids"])))

    # ---- fit -------------------------------------------------------------
    fits = {}
    for spec in SPECS:
        theta, se = fit(spec, tr)
        fits[spec.name] = (spec, theta, se)

    # ---- coefficient table -------------------------------------------------
    rows = []
    for mname in ["habitat", "issf", "issf_int"]:
        spec, theta, se = fits[mname]
        labels = ([f"env:{n}" for n in names] * spec.env + [f"move:{m}" for m in MOVE_NAMES] * spec.move
                  + [f"{m}x{n}" for m in MOVE_NAMES for n in names] * spec.inter)
        for lab, b, e in zip(labels, theta.numpy(), se.numpy()):
            rows.append(dict(model=mname, term=lab, coef=b, se=e, z=b / e))
    coef = pd.DataFrame(rows)
    coef.to_csv(os.path.join(OUT_DIR, "pronghorn_issf_1d_coefficients.csv"), index=False)
    pd.set_option("display.width", 200)
    print("\nHabitat selection (standardized covariates; log-RSS per SD at mean movement)")
    tab = coef[coef.term.str.startswith("env:")].pivot(index="term", columns="model", values="coef")
    tabse = coef[coef.term.str.startswith("env:")].pivot(index="term", columns="model", values="se")
    print((tab.round(3).astype(str) + " ± " + (1.96 * tabse).round(3).astype(str)).to_string())

    # ---- movement kernel ----------------------------------------------------
    st = tr["move_stats"]
    mv_rows = [dict(model="tentative (fit to observed steps)", shape=k0, scale=s0,
                    mean_step_m=k0 * s0, kappa=kappa0, mu=mu0)]
    for mname in ["move", "issf", "issf_int"]:
        spec, theta, _ = fits[mname]
        _, w_move, _ = unpack(theta, spec, c)
        mv_rows.append(dict(model=mname, **movement_params(w_move.numpy(), st, k0, s0, kappa0, mu0)))
    mv = pd.DataFrame(mv_rows)
    mv.to_csv(os.path.join(OUT_DIR, "pronghorn_issf_1d_movement.csv"), index=False)
    print("\nSelection-free movement kernel at mean habitat (Avgar et al. 2016)")
    print(mv.round(3).to_string(index=False))

    # habitat-dependent movement: mean step at -1 / +1 SD of each covariate
    spec, theta, _ = fits["issf_int"]
    _, w_move, w_me = unpack(theta, spec, c)
    hd_rows = []
    for j, n in enumerate(names):
        for z in (-1.0, 0.0, 1.0):
            b = w_move.numpy() + z * w_me[:, j].numpy()
            p = movement_params(b, st, k0, s0, kappa0, mu0)
            hd_rows.append(dict(covariate=n, z=z, **p))
    hd = pd.DataFrame(hd_rows)
    hd.to_csv(os.path.join(OUT_DIR, "pronghorn_issf_1d_habitat_movement.csv"), index=False)
    print("\nMean selection-free daily step (m) with the endpoint covariate at -1/0/+1 SD")
    print(hd.pivot(index="covariate", columns="z", values="mean_step_m").round(0).to_string())

    # ---- forecasts ------------------------------------------------------------
    print("\nOne-day-ahead forecasts (100 candidates; energy score in m, lower is better)")
    ev_rows, preds = [], {}
    for s in SPLITS[1:]:
        d = data[s]
        env, move = d["env"], d["move"]
        ll_obs = {}
        for mname, (spec, theta, _) in fits.items():
            if mname == "issf_int":
                model = to_linear_step_select(theta, spec, c)
                with torch.no_grad():
                    lg = model({"env": env, "move": move, "time": None}).double()
                lg_check = logits_fn(theta, spec, env.double(), move.double())
                assert torch.allclose(lg - lg[:, :1], lg_check - lg_check[:, :1], atol=1e-3)
            else:
                lg = logits_fn(theta, spec, env.double(), move.double())
            nll_obs = float(-(lg[:, -1] - torch.logsumexp(lg, 1)).mean())
            ll_obs[mname] = nll_obs
            probs = torch.softmax(lg[:, :-1], dim=1).float()      # exclude observed
            pred = dict(prediction_kind="discrete", geometry=LOCAL_GEOMETRY,
                        point_id_start=d["point_id_start"],
                        coords_m=d["candidate_xy_m"][:, :-1, :].float(), probs=probs)
            _, met = study.evaluate(pred, timescale=TIMESCALE, split=s)
            preds[(s, mname)] = probs.numpy()
            ev_rows.append(dict(split=s, model=mname, nll_101=nll_obs,
                                energy_score_m=met["energy_score"],
                                accuracy=met.get("accuracy"), calibration=met.get("calibration"),
                                n_scored=met.get("n_steps_scored")))
        # no-move baseline: predict the start location
        n = len(d["point_id_start"])
        pred = dict(prediction_kind="deterministic", geometry=LOCAL_GEOMETRY,
                    point_id_start=d["point_id_start"], dx_m=torch.zeros(n), dy_m=torch.zeros(n))
        _, met = study.evaluate(pred, timescale=TIMESCALE, split=s)
        ev_rows.append(dict(split=s, model="no_move", nll_101=np.nan,
                            energy_score_m=met["energy_score"], accuracy=met.get("accuracy"),
                            calibration=met.get("calibration"), n_scored=met.get("n_steps_scored")))
    ev = pd.DataFrame(ev_rows)
    ev.to_csv(os.path.join(OUT_DIR, "pronghorn_issf_1d_forecasts.csv"), index=False)
    print(ev.round(4).to_string(index=False))
    print(f"(NLL of the observed endpoint among 101 points; uniform = {np.log(101):.4f})")

    # ---- posterior predictive simulation ---------------------------------------
    s = "test_temporal"
    d = data[s]
    ppc = {}
    j_elev = names.index("elevation") if "elevation" in names else 0
    j_ndvi = names.index("ndvi") if "ndvi" in names else 0
    for mname in ["kernel", "move", "habitat", "issf_int"]:
        P = preds[(s, mname)]
        cum = P.cumsum(1)
        u = rng.random((len(P), 1))
        pick = np.minimum((cum < u).sum(1), P.shape[1] - 1)
        idx = np.arange(len(P))
        ppc[mname] = dict(
            step=np.hypot(*d["candidate_xy_m"][idx, pick, :].numpy().T),
            elev=d["env"][idx, j_elev, pick].numpy(),
            ndvi=d["env"][idx, j_ndvi, pick].numpy())
    xy_obs = d["truth_xy_m"].numpy()
    ppc["observed"] = dict(step=np.hypot(xy_obs[:, 0], xy_obs[:, 1]),
                           elev=d["env"][:, j_elev, -1].numpy(),
                           ndvi=d["env"][:, j_ndvi, -1].numpy())
    print(f"\nPosterior predictive simulation on {s} (one simulated endpoint per step)")
    pp_rows = []
    for mname, v in ppc.items():
        pp_rows.append(dict(source=mname, median_step_m=np.median(v["step"]),
                            mean_elev_sd=v["elev"].mean(), mean_ndvi_sd=v["ndvi"].mean()))
    pp = pd.DataFrame(pp_rows)
    print(pp.round(3).to_string(index=False))
    pp.to_csv(os.path.join(OUT_DIR, "pronghorn_issf_1d_ppc.csv"), index=False)

    # ---- figure -----------------------------------------------------------------
    make_figure(study, coef, names, hd, ev, ppc, data, preds, k0, s0, mv)
    print(f"\nwrote {FIG} and CSVs in {OUT_DIR}")


def make_figure(study, coef, names, hd, ev, ppc, data, preds, k0, s0, mv):
    from scipy import stats
    fig, ax = plt.subplots(2, 3, figsize=(21, 12.5))

    # (a) tracks
    a = ax[0, 0]
    t = pd.read_csv(study.trajectories_path)
    ids = sorted(t["individual-local-identifier"].astype(str).unique())
    cat = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
    for i, ind in enumerate(ids):
        g = t[t["individual-local-identifier"].astype(str) == ind]
        a.plot(g["location-long"], g["location-lat"], lw=0.6, color=cat[i % len(cat)],
               label=f"ID {ind}")
    a.set_xlabel("longitude"); a.set_ylabel("latitude")
    a.xaxis.set_major_locator(plt.MaxNLocator(4))
    a.set_title("(a) pronghorn tracks")
    a.legend(fontsize=7, ncol=2, loc="upper left")

    # (b) habitat selection coefficients
    a = ax[0, 1]
    order = names
    for k, (mname, off) in enumerate([("habitat", -0.22), ("issf", 0.0), ("issf_int", 0.22)]):
        sub = coef[(coef.model == mname) & coef.term.str.startswith("env:")].set_index("term")
        y = np.arange(len(order)) + off
        b = sub.loc[[f"env:{n}" for n in order], "coef"].values
        e = 1.96 * sub.loc[[f"env:{n}" for n in order], "se"].values
        a.errorbar(b, y, xerr=e, fmt="o", ms=5, color=C[mname], capsize=2, lw=1.5,
                   label={"habitat": "SSA (habitat only)", "issf": "iSSF",
                          "issf_int": "iSSF + interactions"}[mname])
    a.axvline(0, color="#9c9c9c", lw=1)
    a.set_yticks(range(len(order))); a.set_yticklabels([LABEL.get(n, n) for n in order])
    a.invert_yaxis()
    a.set_xlabel("selection coefficient (log-RSS per SD)")
    a.set_title("(b) habitat selection, 95% CI")
    a.legend(fontsize=7, loc="upper right")

    # (c) step-length kernels
    a = ax[0, 2]
    obs = np.hypot(*data["train"]["truth_xy_m"].numpy().T)
    x = np.linspace(1, np.quantile(obs, 0.99), 300)
    a.hist(obs, bins=60, range=(0, x[-1]), density=True, color="#d9d9d9",
           label="observed daily steps (train)")
    a.plot(x, stats.gamma.pdf(x, k0, scale=s0), color=C["kernel"], lw=2, ls="--",
           label="tentative gamma")
    r = mv.set_index("model").loc["issf_int"]
    a.plot(x, stats.gamma.pdf(x, r["shape"], scale=r["scale"]), color=C["issf_int"], lw=2,
           label="selection-free (iSSF)")
    a.set_xlabel("daily step length (m)"); a.set_ylabel("density")
    a.set_title("(c) movement kernel")
    a.legend(fontsize=7)

    # (d) habitat-dependent movement
    a = ax[1, 0]
    piv = hd.pivot(index="covariate", columns="z", values="mean_step_m").loc[names]
    y = np.arange(len(names))
    for yy, (lo, mid, hi) in zip(y, piv[[-1.0, 0.0, 1.0]].values):
        a.plot([lo, hi], [yy, yy], color="#c8c8c8", lw=2, zorder=1)
    a.scatter(piv[-1.0], y, s=60, color=SEQ[1], edgecolor="white", lw=1.5, zorder=2, label="−1 SD")
    a.scatter(piv[1.0], y, s=60, color=SEQ[3], edgecolor="white", lw=1.5, zorder=2, label="+1 SD")
    a.axvline(piv[0.0].iloc[0], color="#9c9c9c", lw=1, ls="--", label="mean habitat")
    a.set_yticks(y); a.set_yticklabels([LABEL.get(n, n) for n in names]); a.invert_yaxis()
    a.set_xlabel("mean selection-free daily step (m)")
    a.set_title("(d) movement depends on habitat")
    a.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=3,
             title="endpoint covariate at", title_fontsize=7)

    # (e) example forecast
    a = ax[1, 1]
    s = "test_temporal"
    d = data[s]
    P = preds[(s, "issf_int")]
    # a typical step among the more confident forecasts (90th percentile of max prob)
    mx = P.max(1)
    i = int(np.argsort(mx)[int(0.9 * len(mx))])
    xy = d["candidate_xy_m"][i, :-1, :].numpy() / 1000
    o = np.argsort(P[i])                       # high-probability points drawn last
    sc = a.scatter(xy[o, 0], xy[o, 1], c=P[i][o],
                   cmap=plt.matplotlib.colors.LinearSegmentedColormap.from_list("seq", SEQ),
                   vmin=0, s=20 + 400 * P[i][o] / P[i].max(), edgecolor="white", lw=0.5)
    tx, ty = d["truth_xy_m"][i].numpy() / 1000
    a.scatter([0], [0], marker="s", s=60, color=C["observed"], label="start")
    a.scatter([tx], [ty], marker="*", s=200, color=C["habitat"], edgecolor="white", lw=1,
              label="observed endpoint")
    a.set_aspect("equal"); a.set_xlabel("east (km)"); a.set_ylabel("north (km)")
    a.set_title("(e) a one-day iSSF forecast")
    cb = fig.colorbar(sc, ax=a, fraction=0.046); cb.set_label("probability")
    a.legend(fontsize=7, loc="lower left")

    # (f) posterior predictive simulation: endpoint elevation
    a = ax[1, 2]
    bins = np.linspace(-2.5, 3.0, 45)
    for mname, lab in [("kernel", "movement kernel only"), ("habitat", "SSA (habitat only)"),
                       ("issf_int", "iSSF + interactions")]:
        a.hist(ppc[mname]["elev"], bins=bins, density=True, histtype="step", lw=2,
               color=C[mname], label=lab)
    a.hist(ppc["observed"]["elev"], bins=bins, density=True, color="#d9d9d9", label="observed")
    a.set_xlabel("endpoint elevation (SD from study mean)"); a.set_ylabel("density")
    a.set_title("(f) simulated vs observed endpoints")
    h, l = a.get_legend_handles_labels()
    a.legend(h[::-1], l[::-1], fontsize=7)

    fig.tight_layout()
    os.makedirs(os.path.dirname(FIG), exist_ok=True)
    fig.savefig(FIG, dpi=150)


if __name__ == "__main__":
    main()
