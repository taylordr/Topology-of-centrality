"""Monthly histograms of observed 1-day pronghorn steps (the 20,767 non-overlapping
pairs of pronghorn_issf_monthly_cv.py): step length, turning angle and heading,
50 bins each; angles as radial (rose) histograms.

Turning angle: 0 = straight on (top), positive = right turn (clockwise).
Heading: compass bearing of the step, north at top, clockwise.
Bar height = share of the month's steps in the bin; axes shared across months.

Usage: python movement/pronghorn_monthly_histograms.py
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import figstyle  # noqa: E402,F401
import matplotlib.pyplot as plt  # noqa: E402

DATA = os.path.join(os.environ.get("MOVEBENCH_DATA_ROOT", "/home/user/movebench_data"),
                    "releases/1.0.0/studies/aikens2024_pronghorn/steps-1d.csv")
PAIRS = os.path.join(HERE, "results", "pronghorn_monthly_cv_folds.csv")
FIG = os.path.join(os.path.dirname(HERE), "figures", "pronghorn_monthly_histograms.png")
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
NBINS = 50
C_STEP, C_TURN, C_HEAD = "#257de0", "#008a17", "#f47230"


def main():
    steps = pd.read_csv(DATA, usecols=["point_id_start", "step_length_m", "turn_angle_rad", "start_bearing"])
    d = pd.read_csv(PAIRS).merge(steps, on="point_id_start")
    d["km"] = d.step_length_m / 1000
    d["turn"] = np.angle(np.exp(1j * d.turn_angle_rad))
    d["head"] = np.mod(d.start_bearing + d.turn_angle_rad, 2 * np.pi)

    l_edges = np.linspace(0, np.ceil(d.km.max()), NBINS + 1)
    a_edges = np.linspace(-np.pi, np.pi, NBINS + 1)
    h_edges = np.linspace(0, 2 * np.pi, NBINS + 1)
    w = 2 * np.pi / NBINS

    def share(x, e):
        return np.histogram(x, e)[0] / len(x)

    by = {m: d[d.month == i + 1] for i, m in enumerate(MONTHS)}
    lmax = max(share(g.km, l_edges).max() for g in by.values()) * 1.08
    rmax = max(max(share(g.turn, a_edges).max(), share(g["head"], h_edges).max()) for g in by.values()) * 1.05

    fig = plt.figure(figsize=(30, 18))
    gs = fig.add_gridspec(4, 3, hspace=0.55, wspace=0.18)
    for i, m in enumerate(MONTHS):
        g = by[m]
        sub = gs[i // 3, i % 3].subgridspec(1, 3, wspace=0.55, width_ratios=[1.3, 1, 1])
        a = fig.add_subplot(sub[0, 0])
        a.bar(l_edges[:-1], share(g.km, l_edges), width=np.diff(l_edges), align="edge",
              color=C_STEP, edgecolor="white", lw=0.3)
        med = g.km.median()
        a.axvline(med, color="#191919", lw=1, ls="--")
        a.text(0.97, 0.95, f"n = {len(g)}\nmedian {med:.2f} km\nmean {g.km.mean():.2f} km",
               transform=a.transAxes, ha="right", va="top", fontsize=7)
        a.set_ylim(0, lmax); a.set_xlim(0, l_edges[-1])
        a.set_xlabel("step length (km)", fontsize=8)
        a.set_ylabel("share of steps", fontsize=8)
        a.tick_params(labelsize=7)
        a.set_title(m, loc="left", fontsize=13, fontweight="bold")

        for k, (col, x, e, lab, c) in enumerate([(1, g.turn, a_edges, "turning angle", C_TURN),
                                                  (2, g["head"], h_edges, "heading", C_HEAD)]):
            p = fig.add_subplot(sub[0, col], projection="polar")
            p.bar(e[:-1], share(x, e), width=w, align="edge", color=c, edgecolor="white", lw=0.3)
            p.set_theta_zero_location("N"); p.set_theta_direction(-1)
            p.set_ylim(0, rmax)
            p.set_yticklabels([])
            p.set_rlabel_position(45)
            if lab == "heading":
                p.set_xticks(np.radians([0, 90, 180, 270])); p.set_xticklabels(["N", "E", "S", "W"])
                r = np.mean(np.exp(1j * x)); hdg = np.degrees(np.angle(r)) % 360
                note = f"mean {hdg:.0f}°, R={abs(r):.2f}"
            else:
                p.set_xticks(np.radians([0, 90, 180, 270]))
                p.set_xticklabels(["ahead", "right", "back", "left"])
                note = f"P(|turn|<90°) {np.mean(np.abs(x) < np.pi / 2):.2f}"
            p.tick_params(labelsize=7, pad=-2)
            p.set_title(f"{lab}\n{note}", fontsize=8, pad=10)
    fig.suptitle("Pronghorn 1-day steps by month (non-overlapping pairs, 50 bins each; "
                 f"rose radius max = {rmax:.3f} share of steps)", fontsize=15, y=0.93)
    fig.savefig(FIG, dpi=130, bbox_inches="tight")
    print("wrote", FIG)


if __name__ == "__main__":
    main()
