"""Six-panel summary of what role profiles reveal across the corpus
(run corpus_roles.py and corpus_nulls.py first)."""
from pathlib import Path

import numpy as np
import pandas as pd

import figstyle  # noqa: F401
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import linkage, dendrogram
from scipy.spatial.distance import squareform

from node_roles import COLOR
from corpus_figure import DCOL, DOM_ORDER, NLAB, M, MLAB

R = ["initiator", "extender", "closer", "merger", "merger+closer"]


def main(out=Path("figures"), data=Path("corpus")):
    df = pd.read_csv(data / "role_profiles.csv")
    nl = pd.read_csv(data / "null_profiles.csv")
    pr = df[df.measure == "pagerank"]
    top = pr[pr.direction == "top"].set_index("network")
    bot = pr[pr.direction == "bottom"].set_index("network")
    dom = top["domain"]
    fig, axs = plt.subplots(2, 3, figsize=(19, 12))
    fig.subplots_adjust(hspace=0.55, wspace=0.4)
    lines = []

    # (a) density
    ax = axs[0, 0]
    for d, s, mk in (("top", top, "o"), ("bottom", bot, "s")):
        r = np.corrcoef(np.log(s.mean_degree), s.closer)[0, 1]
        ax.scatter(s.mean_degree, 100 * s.closer, c=[DCOL[x] for x in s.domain], marker=mk, s=60,
                   edgecolor="white", label=f"{d}-first (r = {r:.2f})")
    ax.set_xscale("log")
    from matplotlib.ticker import FixedLocator, NullLocator, FixedFormatter
    ax.xaxis.set_major_locator(FixedLocator([3, 5, 10, 20, 40]))
    ax.xaxis.set_major_formatter(FixedFormatter(["3", "5", "10", "20", "40"]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlabel("mean degree", fontsize=8)
    ax.set_ylabel("% of nodes that are closers", fontsize=8)
    for k in ("power_grid", "yeast_ppi", "facebook", "jazz"):
        ax.annotate(f"{NLAB.get(k, k)} {100 * top.loc[k, 'closer']:.0f}%", (top.loc[k, "mean_degree"], 100 * top.loc[k, "closer"]),
                    fontsize=6.5, xytext={"facebook": (-60, -12), "jazz": (-50, 6), "power_grid": (6, 4), "yeast_ppi": (6, -10)}[k], textcoords="offset points")
    leg = ax.legend(fontsize=6.5, frameon=False, loc="lower right")
    for h in leg.legend_handles:
        h.set_color("#6e7681")
    ax.set_title("(a) Density sets the baseline:\ncloser share tracks mean degree", fontsize=8.5, loc="left")

    # (b) extenders by domain
    ax = axs[0, 1]
    for i, d in enumerate(DOM_ORDER):
        v = 100 * top[top.domain == d].extender
        ax.bar(i, v.mean(), color=DCOL[d], alpha=0.35, width=0.7)
        ax.scatter(np.full(len(v), i) + np.linspace(-0.18, 0.18, len(v)), v, color=DCOL[d], s=30, zorder=3)
        ax.text(i, v.mean() + 2, f"{v.mean():.0f}%", ha="center", fontsize=8, fontweight="bold")
    ax.annotate("yeast PPI 63%", (2 + 0.18, 100 * top.loc["yeast_ppi", "extender"]), xytext=(-75, -2),
                textcoords="offset points", fontsize=6.5)
    ax.set_xticks(range(4))
    ax.set_xticklabels(["social", "infor-\nmation", "bio-\nlogical", "techno-\nlogical"], fontsize=7)
    ax.set_ylabel("% top-first extenders (PageRank)", fontsize=8)
    ax.set_title("(b) Biological and technological networks\ngrow by extension, not social ones", fontsize=8.5, loc="left")

    # (c) technological: initiators, mergers top; mergers, closers bottom
    ax = axs[0, 2]
    feats = [("top", "initiator", "top-first\ninitiators"), ("top", "merger", "top-first\nmergers"),
             ("bottom", "merger", "bottom-\nfirst\nmergers"), ("bottom", "closer", "bottom-\nfirst\nclosers")]
    w = 0.2
    for j, d in enumerate(DOM_ORDER):
        vals = []
        for dr, r_, _ in feats:
            s = (top if dr == "top" else bot)
            vals.append(100 * s[s.domain == d][r_].mean())
        xs = np.arange(len(feats)) + (j - 1.5) * w
        ax.bar(xs, vals, width=w, color=DCOL[d], label=d)
        if d == "technological":
            for x, v in zip(xs, vals):
                ax.text(x, v + 0.6, f"{v:.0f}", ha="center", fontsize=6.5, fontweight="bold", color=DCOL[d])
    ax.set_xticks(range(len(feats)))
    ax.set_xticklabels([f[2] for f in feats], fontsize=6.5)
    ax.set_ylabel("% of nodes (PageRank, domain mean)", fontsize=8)
    ax.legend(fontsize=6.5, frameon=False, ncol=2, loc="upper left")
    ax.set_ylim(0, 33)
    ax.set_title("(c) Technological networks: many local centers,\nmuch glue, few redundant ties", fontsize=8.5, loc="left")

    # (d) social peripheries: bottom-first closers and mergers vs null
    ax = axs[1, 0]
    s = nl[(nl.measure == "pagerank") & (nl.direction == "bottom")].pivot_table(index="network", columns="role", values="diff")
    soc = [k for k in s.index if dom[k] == "social"]
    soc = sorted(soc, key=lambda k: -s.loc[k, "closer"])
    y = np.arange(len(soc))[::-1]
    ax.barh(y + 0.2, 100 * s.loc[soc, "closer"], height=0.38, color=COLOR["closer"], label="closers")
    ax.barh(y - 0.2, 100 * s.loc[soc, "merger"], height=0.38, color=COLOR["merger"], label="mergers")
    for yy, k in zip(y, soc):
        v = 100 * s.loc[k, "closer"]
        if abs(v) >= 5:
            ax.text(v + (0.5 if v > 0 else -0.5), yy + 0.2, f"{v:+.0f}", va="center", fontsize=6.5,
                    ha="left" if v > 0 else "right")
        v = 100 * s.loc[k, "merger"]
        if abs(v) >= 5:
            ax.text(0.5, yy - 0.2, f"{v:+.0f}", va="center", ha="left", fontsize=6.5, color=COLOR["merger"])
    ax.axvline(0, color="black", lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels([NLAB.get(k, k) for k in soc], fontsize=7, color=DCOL["social"])
    ax.set_xlabel("bottom-first, observed − rewired (points)", fontsize=8)
    ax.legend(fontsize=6.5, frameon=False, loc="lower right")
    ax.set_title("(d) Social peripheries close their\nown cycles and need fewer mergers", fontsize=8.5, loc="left")

    # (e) no rich club: top-first extenders and closers vs null
    ax = axs[1, 1]
    s = nl[(nl.measure == "pagerank") & (nl.direction == "top")].pivot_table(index="network", columns="role", values="diff")
    focus = ["ca_grqc", "netscience", "diseasome", "yeast_ppi"]
    rest = [k for k in s.index if k not in focus]
    ax.scatter(100 * s.loc[rest, "extender"], 100 * s.loc[rest, "closer"], c=[DCOL[dom[k]] for k in rest], s=35,
               alpha=0.45, edgecolor="none")
    ax.scatter(100 * s.loc[focus, "extender"], 100 * s.loc[focus, "closer"], c=[DCOL[dom[k]] for k in focus], s=80,
               edgecolor="black", lw=0.8)
    for k in focus:
        ax.annotate(f"{NLAB.get(k, k)} ({100 * s.loc[k, 'extender']:+.0f}, {100 * s.loc[k, 'closer']:+.0f})",
                    (100 * s.loc[k, "extender"], 100 * s.loc[k, "closer"]), fontsize=6.5, xytext=(-6, 3),
                    textcoords="offset points", ha="right")
    ax.axhline(0, color="#9aa4b0", lw=0.8)
    ax.axvline(0, color="#9aa4b0", lw=0.8)
    ax.set_xlabel("top-first extenders, observed − rewired (points)", fontsize=8)
    ax.set_ylabel("top-first closers, observed − rewired (points)", fontsize=8)
    ax.set_title("(e) Hubs of coauthorship and biological\nnetworks are not tied together (no rich club)", fontsize=8.5, loc="left")

    # (f) measures by role profile
    ax = axs[1, 2]
    D = pd.read_csv(data / "measure_profile_distance.csv", index_col=0).loc[M, M].values
    Z = linkage(squareform(D, checks=False), "average")
    dendrogram(Z, labels=[MLAB[m] for m in M], orientation="right", ax=ax, color_threshold=0.12,
               above_threshold_color="#9aa4b0", leaf_font_size=7.5)
    ax.set_xlabel("distance between role profiles", fontsize=8)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.set_title("(f) Role profiles pair PageRank with degree\nand eigenvector with closeness", fontsize=8.5, loc="left")
    for a in axs.flat:
        a.tick_params(labelsize=7)
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
    fig.savefig(out / "corpus_findings.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
