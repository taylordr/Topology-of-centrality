"""True vs predicted 1-day steps by month: step length and heading, 50 bins each.

True: the observed steps of the test pairs (shuffled 60/20/20 split of
pronghorn_issf_monthly_cv.py). Predicted: each month's iSSF (habitat at y, terms
and ridge chosen on validation, fitted on train), forecast for the same test
pairs. The predicted histogram is exact, not sampled: every test pair contributes
its forecast probabilities over its 100 MoveBench candidates, so

    predicted share in bin b = mean over test pairs of sum_{candidates in b} P(candidate).

With --habitat x the models use habitat at the start x instead of the endpoint y
(pronghorn_issf_habitat_at_x.py); test pairs are then those with known h(x).

Forecasts are cached in movement/results/pronghorn_monthly_pred_hist[_x].npz.

Usage:
    export MOVEBENCH_DATA_ROOT=/path/to/data
    python movement/pronghorn_monthly_histograms_pred.py [--habitat y|x]
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import figstyle  # noqa: E402,F401
import matplotlib.pyplot as plt  # noqa: E402

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
NBINS = 50
HABITAT = sys.argv[sys.argv.index("--habitat") + 1] if "--habitat" in sys.argv else "y"
SUFFIX = "" if HABITAT == "y" else "_x"
CACHE = os.path.join(HERE, "results", f"pronghorn_monthly_pred_hist{SUFFIX}.npz")
FOLDS = os.path.join(HERE, "results", "pronghorn_monthly_cv_folds.csv")
FIG = os.path.join(os.path.dirname(HERE), "figures", f"pronghorn_monthly_histograms_pred{SUFFIX}.png")
COL = {"true": "#191919", "pred_step": "#257de0", "pred_head": "#f47230"}


def forecasts():
    """Per month: true step (km), true heading, candidate steps/headings and P."""
    if os.path.exists(CACHE):
        z = np.load(CACHE)
        return {k: z[k] for k in z.files}
    import pronghorn_issf_monthly_cv as cv
    from movebench import Study
    sel, _ = cv.load_pairs(Study(cv.STUDY_ID, release="1.0.0"))
    n = len(sel["month"])
    perm = np.random.default_rng(cv.SEED).permutation(n)
    n_tr, n_va = int(cv.FRAC[0] * n), int(cv.FRAC[1] * n)
    fold = np.empty(n, dtype=object)
    fold[perm[:n_tr]], fold[perm[n_tr:n_tr + n_va]], fold[perm[n_tr + n_va:]] = "train", "validation", "test"
    saved = pd.read_csv(FOLDS)
    assert (saved.point_id_start.values == sel["point_id_start"].numpy()).all()
    assert (saved.fold.values == fold).all(), "folds differ from pronghorn_issf_monthly_cv.py"
    import torch
    data, has = sel, np.ones(n, bool)
    if HABITAT == "x":
        has = torch.isfinite(sel["env_start"]).all(1).numpy()
        data = dict(sel)
        data["env"] = torch.nan_to_num(sel["env_start"])[:, :, None].expand_as(sel["env"]).contiguous()
    out = {}
    for i, m in enumerate(MONTHS):
        mask = (sel["month"] == i + 1) & has
        tr, va, te = (np.where(mask & (fold == f))[0] for f in ["train", "validation", "test"])
        _, best, ref = cv.tune(data, tr, va)
        theta, _ = cv.fit(best.terms, cv.features(data, tr, ref)[0], best.ridge)
        P = cv.predict(theta, best.terms, cv.features(data, te, ref)[0])
        sl = sel["step_length_m"][te].double().numpy() / 1000
        hd = np.mod(sel["heading"][te].double().numpy(), 2 * np.pi)
        out[f"{m}_true_km"], out[f"{m}_true_head"] = sl[:, -1], hd[:, -1]
        out[f"{m}_cand_km"], out[f"{m}_cand_head"], out[f"{m}_P"] = sl[:, :-1], hd[:, :-1], P
        out[f"{m}_terms"] = np.array(f"{best.terms}, ridge {best.ridge:g}")
        print(f"{m}: {len(te)} test pairs, {best.terms} ridge {best.ridge:g}")
    np.savez_compressed(CACHE, **out)
    return out


def wmedian(x, w):
    o = np.argsort(x)
    c = np.cumsum(w[o])
    return x[o][np.searchsorted(c, 0.5 * c[-1])]


def main():
    draw(forecasts(), FIG, f"habitat at {HABITAT}")


def draw(f, fig_path, label, xmax=None):
    """f: per month '<m>_true_km', '<m>_true_head', '<m>_cand_km', '<m>_cand_head' [n, K] and
    '<m>_P' [n, K] (forecast weights over the K candidates or samples, rows sum to 1)."""
    top = max(max(f[f"{m}_true_km"].max(), f[f"{m}_cand_km"].max()) for m in MONTHS)
    l_edges = np.linspace(0, np.ceil(top) if xmax is None else xmax, NBINS + 1)
    h_edges = np.linspace(0, 2 * np.pi, NBINS + 1)
    w = 2 * np.pi / NBINS

    H = {}
    for m in MONTHS:
        P = f[f"{m}_P"]; n = len(P)
        H[m] = dict(
            true_km=np.histogram(f[f"{m}_true_km"], l_edges)[0] / n,
            pred_km=np.histogram(f[f"{m}_cand_km"].ravel(), l_edges, weights=P.ravel())[0] / n,
            true_hd=np.histogram(f[f"{m}_true_head"], h_edges)[0] / n,
            pred_hd=np.histogram(f[f"{m}_cand_head"].ravel(), h_edges, weights=P.ravel())[0] / n)
    lmax = max(max(H[m]["true_km"].max(), H[m]["pred_km"].max()) for m in MONTHS) * 1.08
    rmax = max(max(H[m]["true_hd"].max(), H[m]["pred_hd"].max()) for m in MONTHS) * 1.05

    fig = plt.figure(figsize=(30, 36))
    gs = fig.add_gridspec(6, 2, hspace=0.5, wspace=0.12)
    for i, m in enumerate(MONTHS):
        sub = gs[i // 2, i % 2].subgridspec(1, 4, wspace=0.45, width_ratios=[1.25, 1.25, 1, 1])
        P = f[f"{m}_P"]; n = len(P)
        tk, ck, th, ch = f[f"{m}_true_km"], f[f"{m}_cand_km"], f[f"{m}_true_head"], f[f"{m}_cand_head"]
        stats_k = {"true": (np.median(tk), tk.mean()),
                   "pred": (wmedian(ck.ravel(), P.ravel()), (P * ck).sum() / n)}
        r_t = np.mean(np.exp(1j * th)); r_p = (P * np.exp(1j * ch)).sum() / n
        stats_h = {"true": r_t, "pred": r_p}
        for k, kind in enumerate(["true", "pred"]):
            a = fig.add_subplot(sub[0, k])
            a.bar(l_edges[:-1], H[m][f"{kind}_km"], width=np.diff(l_edges), align="edge",
                  color=COL["true"] if kind == "true" else COL["pred_step"], edgecolor="white", lw=0.3)
            a.axvline(stats_k[kind][0], color="#e31c1c", lw=1, ls="--")
            x_k = tk if kind == "true" else ck
            w_k = np.full(len(tk), 1.0 / len(tk)) if kind == "true" else P / n
            over = (w_k * (x_k > l_edges[-1])).sum()
            note = f"\n{100 * over:.1f}% beyond {l_edges[-1]:g} km" if over > 0 else ""
            a.text(0.97, 0.95, f"median {stats_k[kind][0]:.2f} km\nmean {stats_k[kind][1]:.2f} km{note}",
                   transform=a.transAxes, ha="right", va="top", fontsize=8)
            a.set_ylim(0, lmax); a.set_xlim(0, l_edges[-1])
            a.set_xlabel("step length (km)", fontsize=8)
            a.tick_params(labelsize=7)
            if k == 0:
                a.set_ylabel("share of steps", fontsize=8)
                a.set_title(f"{m}   (n = {n} test pairs)", loc="left", fontsize=13, fontweight="bold", pad=40)
            else:
                a.set_yticklabels([])
            a.text(0.5, 1.02, "true" if kind == "true" else "predicted", transform=a.transAxes,
                   ha="center", va="bottom", fontsize=10)
        for k, kind in enumerate(["true", "pred"]):
            p = fig.add_subplot(sub[0, 2 + k], projection="polar")
            p.bar(h_edges[:-1], H[m][f"{kind}_hd"], width=w, align="edge",
                  color=COL["true"] if kind == "true" else COL["pred_head"], edgecolor="white", lw=0.3)
            p.set_theta_zero_location("N"); p.set_theta_direction(-1)
            p.set_ylim(0, rmax); p.set_yticklabels([])
            p.set_xticks(np.radians([0, 90, 180, 270])); p.set_xticklabels(["N", "E", "S", "W"])
            p.tick_params(labelsize=7, pad=-2)
            r = stats_h[kind]
            p.set_title(f"{'true' if kind == 'true' else 'predicted'} heading\n"
                        f"mean {np.degrees(np.angle(r)) % 360:.0f}°, R={abs(r):.2f}", fontsize=9, pad=10)
    fig.suptitle(f"True vs predicted, test pairs. Predicted: {label}", fontsize=18, y=1.005)
    fig.savefig(fig_path, dpi=110, bbox_inches="tight")
    plt.close(fig)
    print("wrote", fig_path, "| step-length bins 0 to", l_edges[-1], "km")


if __name__ == "__main__":
    main()
