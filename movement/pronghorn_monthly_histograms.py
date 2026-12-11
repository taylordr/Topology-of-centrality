"""Monthly histograms of observed 2-hour pronghorn steps (the non-overlapping 2-hour
pairs of pronghorn_2h_data.py, all folds): step length and heading, 50 bins each;
heading as a radial (rose) histogram. Step-length axis 0-3 km; the share of
steps beyond it is printed.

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

sys.path.insert(0, HERE)
from pronghorn_2h_data import load  # noqa: E402

FIG = os.path.join(os.path.dirname(HERE), "figures", "pronghorn_2h_histograms.png")
XMAX_KM = 3.0
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
NBINS = 50
C_STEP, C_TURN, C_HEAD = "#257de0", "#008a17", "#f47230"


def main():
    d = load()
    d["km"] = d.step_m / 1000
    d["head"] = d.heading

    l_edges = np.linspace(0, XMAX_KM, NBINS + 1)
    a_edges = np.linspace(-np.pi, np.pi, NBINS + 1)
    h_edges = np.linspace(0, 2 * np.pi, NBINS + 1)
    w = 2 * np.pi / NBINS

    def share(x, e):
        return np.histogram(x, e)[0] / len(x)

    by = {m: d[d.month == i + 1] for i, m in enumerate(MONTHS)}
    lmax = max(share(g.km, l_edges).max() for g in by.values()) * 1.08
    rmax = max(share(g["head"], h_edges).max() for g in by.values()) * 1.05

    fig = plt.figure(figsize=(24, 18))
    gs = fig.add_gridspec(4, 3, hspace=0.55, wspace=0.28)
    for i, m in enumerate(MONTHS):
        g = by[m]
        sub = gs[i // 3, i % 3].subgridspec(1, 2, wspace=0.45, width_ratios=[1.3, 1])
        a = fig.add_subplot(sub[0, 0])
        a.bar(l_edges[:-1], share(g.km, l_edges), width=np.diff(l_edges), align="edge",
              color=C_STEP, edgecolor="white", lw=0.3)
        med = g.km.median()
        a.axvline(med, color="#191919", lw=1, ls="--")
        a.text(0.97, 0.95, f"n = {len(g)}\nmedian {med * 1000:.0f} m\nmean {g.km.mean() * 1000:.0f} m\n"
               f"{100 * (g.km > XMAX_KM).mean():.1f}% beyond {XMAX_KM:g} km",
               transform=a.transAxes, ha="right", va="top", fontsize=7)
        a.set_ylim(0, lmax); a.set_xlim(0, l_edges[-1])
        a.set_xlabel("step length (km)", fontsize=8)
        a.set_ylabel("share of steps", fontsize=8)
        a.tick_params(labelsize=7)
        a.set_title(m, loc="left", fontsize=13, fontweight="bold")

        for k, (col, x, e, lab, c) in enumerate([(1, g["head"], h_edges, "heading", C_HEAD)]):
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
    fig.suptitle("Pronghorn 2-hour steps by month (non-overlapping pairs, 50 bins each; "
                 f"rose radius max = {rmax:.3f} share of steps)", fontsize=15, y=0.93)
    fig.savefig(FIG, dpi=130, bbox_inches="tight")
    print("wrote", FIG)


if __name__ == "__main__":
    main()
