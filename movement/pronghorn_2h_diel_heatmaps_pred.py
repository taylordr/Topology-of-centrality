"""Diel x month heat maps, true vs the monthly gamma habitat-at-x model (2-hour steps).

Each calendar month's gamma model (term set and ridge as selected on validation in
pronghorn_2h_cv.py, refitted on the same training pairs) is applied to that month's
test pairs. Rows: 2-hour window of local time (America/Denver) at the step start;
columns: month. True and predicted values come from the same test pairs.

  figures/pronghorn_2h_diel_step_length_pred.png  mean step: true, predicted, predicted - true
  figures/pronghorn_2h_diel_heading_pred.png      circular median heading with R: true, predicted
  movement/results/pronghorn_2h_diel_cells_pred.csv

Predicted mean step is exact (shape x scale averaged over the cell's pairs);
predicted heading statistics pool 2,000 samples per pair.

Usage: python movement/pronghorn_2h_diel_heatmaps_pred.py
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
import matplotlib.patheffects as pe  # noqa: E402
from pronghorn_2h_data import load, ENV  # noqa: E402
from pronghorn_2h_cv import TIME, MONTHS, ml_fit, ml_params, sample, mean_step  # noqa: E402
from pronghorn_diel_heatmaps import circ_median  # noqa: E402

RES = os.path.join(HERE, "results")
FIG = os.path.join(os.path.dirname(HERE), "figures")
HOURS = np.arange(0, 24, 2)
GRID = np.deg2rad(np.arange(0, 360, 0.5))


def circ_median_pooled(a):
    """Circular median of many angles: grid point minimizing mean circular distance."""
    hist, edges = np.histogram(a, bins=720, range=(0, 2 * np.pi))
    mid = (edges[:-1] + edges[1:]) / 2
    d = np.abs(np.angle(np.exp(1j * (GRID[:, None] - mid[None, :]))))
    return GRID[np.argmin(d @ hist)]


def main():
    rng = np.random.default_rng(0)
    p = load()
    p["sin_hour"], p["cos_hour"] = np.sin(2 * np.pi * p.local_hour / 24), np.cos(2 * np.pi * p.local_hour / 24)
    p["sin_doy"], p["cos_doy"] = np.sin(2 * np.pi * p.doy / 365.25), np.cos(2 * np.pi * p.doy / 365.25)
    COV = ENV + TIME
    sel = pd.read_csv(os.path.join(RES, "pronghorn_2h_selected.csv"))
    sel = sel[sel.family == "gamma"].set_index("model")

    def pack(q, ref=None):
        raw = q[COV].values.astype(float)
        if ref is None:
            ref = (raw.mean(0), np.where(raw.std(0) > 1e-9, raw.std(0), 1.0))
        return dict(step=q.step_m.values, turn=q.turn.values, bearing=q.bearing.values,
                    z=(raw - ref[0]) / ref[1]), ref

    rows = []
    for i, m in enumerate(MONTHS):
        q = p[p.month == i + 1]
        dtr, ref = pack(q[q.fold == "train"])
        te = q[q.fold == "test"]
        dte, _ = pack(te, ref)
        W = ml_fit("gamma", sel.loc[m, "terms"], dtr, sel.loc[m, "ridge"])
        par = ml_params("gamma", W, dte)
        ms = mean_step(par)
        _, h = sample(par, rng)
        hb = (te.local_hour.values // 2) * 2
        for hh in HOURS:
            k = hb == hh
            th = te.heading.values[k & (te.step_m.values > 0)]
            ph = h[k].ravel()
            rt, rp = np.mean(np.exp(1j * th)), np.mean(np.exp(1j * ph))
            rows.append(dict(hour_bin=hh, month=i + 1, n_pairs=k.sum(),
                             true_mean_step_m=te.step_m.values[k].mean(),
                             true_se_m=te.step_m.values[k].std(ddof=1) / np.sqrt(k.sum()),
                             pred_mean_step_m=ms[k].mean(),
                             true_median_heading_deg=np.degrees(circ_median(th)),
                             pred_median_heading_deg=np.degrees(circ_median_pooled(ph)),
                             true_R=abs(rt), pred_R=abs(rp)))
        print(f"  {m}: {sel.loc[m, 'terms']}, ridge {sel.loc[m, 'ridge']:g}, {len(te)} test pairs", flush=True)
    c = pd.DataFrame(rows)
    c.to_csv(os.path.join(RES, "pronghorn_2h_diel_cells_pred.csv"), index=False)

    def piv(col):
        return c.pivot(index="hour_bin", columns="month", values=col).loc[HOURS, range(1, 13)].values

    T, P, SE = piv("true_mean_step_m"), piv("pred_mean_step_m"), piv("true_se_m")
    D = P - T
    r = np.corrcoef(T.ravel(), P.ravel())[0, 1]
    within = np.mean(np.abs(D) <= 2 * SE)
    print(f"cells: n {c.n_pairs.min()}-{c.n_pairs.max()} test pairs; corr(true, pred) {r:.2f}; "
          f"|pred - true| <= 2 SE in {100 * within:.0f}% of cells; mean |pred - true| {np.abs(D).mean():.0f} m")
    for name, M in [("true", T), ("pred", P)]:
        print(f"  {name}: hour means " + " ".join(f"{v:.0f}" for v in M.mean(1)))

    ylab = [f"{h:02d}–{h + 2:02d}" for h in HOURS]

    def axis(ax, title):
        ax.set_xticks(range(12)); ax.set_xticklabels(MONTHS)
        ax.set_yticks(range(12)); ax.set_yticklabels(ylab)
        ax.set_xlabel("month"); ax.set_title(title)

    # step length
    fig, axes = plt.subplots(1, 3, figsize=(38, 11))
    vmax = np.nanpercentile(np.r_[T.ravel(), P.ravel()], 99)
    for ax, M, title in [(axes[0], T, "(a) true (test pairs)"),
                         (axes[1], P, "(b) predicted: gamma, habitat at x + time, monthly")]:
        im = ax.imshow(M, cmap="viridis", vmin=0, vmax=vmax, aspect="auto")
        for i in range(12):
            for j in range(12):
                ax.text(j, i, f"{M[i, j]:.0f}", ha="center", va="center", fontsize=9,
                        color="white" if M[i, j] < 0.6 * vmax else "#191919")
        axis(ax, title)
        fig.colorbar(im, ax=ax, label="mean 2-hour step (m)", shrink=0.85)
    axes[0].set_ylabel("time of day, 2-hour window (Denver local time)")
    lim = np.nanmax(np.abs(D))
    im = axes[2].imshow(D, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
    for i in range(12):
        for j in range(12):
            axes[2].text(j, i, f"{D[i, j]:+.0f}" + ("" if abs(D[i, j]) <= 2 * SE[i, j] else "*"),
                         ha="center", va="center", fontsize=9, color="#191919")
    axis(axes[2], "(c) predicted − true  (* = beyond 2 SE of the true mean)")
    fig.colorbar(im, ax=axes[2], label="difference (m)", shrink=0.85)
    fig.suptitle(f"Mean 2-hour step length by time of day and month, {int(c.n_pairs.sum())} test pairs "
                 f"({c.n_pairs.min()}–{c.n_pairs.max()} per cell); correlation over cells {r:.2f}",
                 fontsize=18, y=1.01)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "pronghorn_2h_diel_step_length_pred.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)

    # heading
    fig, axes = plt.subplots(1, 2, figsize=(26, 10.5))
    for ax, hk, rk, title in [(axes[0], "true_median_heading_deg", "true_R", "(a) true (test pairs)"),
                              (axes[1], "pred_median_heading_deg", "pred_R",
                               "(b) predicted: gamma, habitat at x + time, monthly (2,000 samples per pair)")]:
        H, R = piv(hk), piv(rk)
        im = ax.imshow(H, cmap="twilight", vmin=0, vmax=360, aspect="auto")
        for i in range(12):
            for j in range(12):
                ax.text(j, i, f"{H[i, j]:.0f}°\nR {R[i, j]:.2f}", ha="center", va="center", fontsize=8.5,
                        color="white", path_effects=[pe.withStroke(linewidth=2, foreground="#191919")])
        axis(ax, title)
        cb = fig.colorbar(im, ax=ax, ticks=[0, 90, 180, 270, 360], shrink=0.85)
        cb.ax.set_yticklabels(["N 0°", "E 90°", "S 180°", "W 270°", "N 360°"])
    axes[0].set_ylabel("time of day, 2-hour window (Denver local time)")
    fig.suptitle("Median heading of 2-hour steps (compass degrees; R = mean resultant length, "
                 "0 = no preferred direction)", fontsize=18, y=1.01)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "pronghorn_2h_diel_heading_pred.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)
    tR, pR = piv("true_R"), piv("pred_R")
    dh = np.degrees(np.abs(np.angle(np.exp(1j * np.deg2rad(piv("true_median_heading_deg")
                                                          - piv("pred_median_heading_deg"))))))
    print(f"heading: true R median {np.median(tR):.2f} (max {tR.max():.2f}); predicted R median "
          f"{np.median(pR):.2f} (max {pR.max():.2f}); median |true - pred| median heading {np.median(dh):.0f}°")


if __name__ == "__main__":
    main()
