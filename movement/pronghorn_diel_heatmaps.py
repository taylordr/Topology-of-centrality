"""Diel x seasonal heat maps of true pronghorn movement from the 2-hour GPS fixes.

Steps: consecutive fixes of one individual exactly 2 h apart (all MoveBench
trajectories, all individuals). Rows: 2-hour window of local time
(America/Denver) at the step's start; columns: calendar month.

  figures/pronghorn_diel_step_length.png   mean 2-hour step length (m)
  figures/pronghorn_diel_heading.png       circular median heading (compass, cyclic colours),
                                           with the mean resultant length R in each cell
                                           (R near 0 = no preferred direction)

Usage: python movement/pronghorn_diel_heatmaps.py
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import figstyle  # noqa: E402,F401
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.patheffects as pe  # noqa: E402

TRAJ = os.path.join(os.environ.get("MOVEBENCH_DATA_ROOT", "/home/user/movebench_data"),
                    "releases/1.0.0/studies/aikens2024_pronghorn/trajectories.csv")
OUT = os.path.join(HERE, "results", "pronghorn_diel_month_cells.csv")
FIG_L = os.path.join(os.path.dirname(HERE), "figures", "pronghorn_diel_step_length.png")
FIG_H = os.path.join(os.path.dirname(HERE), "figures", "pronghorn_diel_heading.png")
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
TZ = "America/Denver"


def circ_median(a):
    """Angle among the data minimizing the mean circular distance to all points."""
    d = np.abs(np.angle(np.exp(1j * (a[:, None] - a[None, :]))))
    return a[np.argmin(d.sum(1))]


def steps():
    t = pd.read_csv(TRAJ, usecols=["individual-id", "location-lat", "location-long", "timestamp"])
    t["timestamp"] = pd.to_datetime(t["timestamp"], utc=True)
    t = t.sort_values(["individual-id", "timestamp"]).reset_index(drop=True)
    lat0 = np.deg2rad(t["location-lat"].mean())
    e = np.deg2rad(t["location-long"].values) * 6371000 * np.cos(lat0)
    n = np.deg2rad(t["location-lat"].values) * 6371000
    same = t["individual-id"].values[1:] == t["individual-id"].values[:-1]
    dt = (t["timestamp"].values[1:] - t["timestamp"].values[:-1]) / np.timedelta64(1, "h")
    ok = same & (dt == 2)
    de, dn = (e[1:] - e[:-1])[ok], (n[1:] - n[:-1])[ok]
    start = t["timestamp"].iloc[:-1][ok].dt.tz_convert(TZ)
    return pd.DataFrame({"step_m": np.hypot(de, dn), "heading": np.mod(np.arctan2(de, dn), 2 * np.pi),
                         "hour_bin": (start.dt.hour.values // 2) * 2, "month": start.dt.month.values})


def main():
    s = steps()
    s_move = s[s.step_m > 0]
    rows = []
    for (h, m), g in s.groupby(["hour_bin", "month"]):
        gh = s_move[(s_move.hour_bin == h) & (s_move.month == m)].heading.values
        r = np.mean(np.exp(1j * gh))
        rows.append(dict(hour_bin=h, month=m, n_steps=len(g), mean_step_m=g.step_m.mean(),
                         median_step_m=g.step_m.median(), median_heading_deg=np.degrees(circ_median(gh)),
                         mean_heading_deg=np.degrees(np.angle(r)) % 360, R=abs(r)))
    c = pd.DataFrame(rows)
    c.to_csv(OUT, index=False)
    print(f"{len(s)} two-hour steps; cells: n {c.n_steps.min()}-{c.n_steps.max()}")

    hours = np.arange(0, 24, 2)
    ylab = [f"{h:02d}–{h + 2:02d}" for h in hours]
    L = c.pivot(index="hour_bin", columns="month", values="mean_step_m").loc[hours, range(1, 13)].values
    H = c.pivot(index="hour_bin", columns="month", values="median_heading_deg").loc[hours, range(1, 13)].values
    R = c.pivot(index="hour_bin", columns="month", values="R").loc[hours, range(1, 13)].values

    # mean step length
    fig, ax = plt.subplots(figsize=(11, 8))
    im = ax.imshow(L, cmap="viridis", aspect="auto")
    for i in range(12):
        for j in range(12):
            ax.text(j, i, f"{L[i, j]:.0f}", ha="center", va="center", fontsize=8,
                    color="white" if L[i, j] < np.nanpercentile(L, 60) else "#191919")
    ax.set_xticks(range(12)); ax.set_xticklabels(MONTHS)
    ax.set_yticks(range(12)); ax.set_yticklabels(ylab)
    ax.set_xlabel("month"); ax.set_ylabel(f"time of day, 2-hour window ({TZ.split('/')[1]} local time)")
    ax.set_title("Mean 2-hour step length of true pronghorn movement (m)")
    fig.colorbar(im, ax=ax, label="mean step length (m)")
    fig.tight_layout(); fig.savefig(FIG_L, dpi=150); plt.close(fig)

    # median heading, cyclic colour map
    fig, ax = plt.subplots(figsize=(15, 10))
    im = ax.imshow(H, cmap="twilight", vmin=0, vmax=360, aspect="auto")
    for i in range(12):
        for j in range(12):
            ax.text(j, i, f"{H[i, j]:.0f}°\nR {R[i, j]:.2f}", ha="center", va="center", fontsize=8,
                    color="white", path_effects=[pe.withStroke(linewidth=2, foreground="#191919")])
    ax.set_xticks(range(12)); ax.set_xticklabels(MONTHS)
    ax.set_yticks(range(12)); ax.set_yticklabels(ylab)
    ax.set_xlabel("month"); ax.set_ylabel(f"time of day, 2-hour window ({TZ.split('/')[1]} local time)")
    ax.set_title("Median heading of true 2-hour steps\n(compass degrees; R = mean resultant length, 0 = no preferred direction)")
    cb = fig.colorbar(im, ax=ax, ticks=[0, 90, 180, 270, 360])
    cb.ax.set_yticklabels(["N 0°", "E 90°", "S 180°", "W 270°", "N 360°"])
    fig.tight_layout(); fig.savefig(FIG_H, dpi=150); plt.close(fig)
    print("wrote", FIG_L, FIG_H, OUT)


if __name__ == "__main__":
    main()
