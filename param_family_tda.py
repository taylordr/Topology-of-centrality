"""One-parameter centrality families on the karate club: PageRank and Katz.

Repeats the pilot-study figures for a single measure at six parameter values:

* PageRank, alpha = probability of following an edge rather than teleporting
  (alpha -> 1 gives degree on an undirected graph);
* Katz, attenuation alpha in (0, 1/lambda_1), reported as alpha * lambda_1
  (alpha -> 0 gives degree, alpha -> 1/lambda_1 gives eigenvector centrality).

For each family ``<fam>`` in {pagerank, katz} this writes to ``figures/``:

* ``<fam>_alpha_heatmap.png``   - parameter x nodes, each row min-max scaled,
  with the limiting measures as reference rows
* ``<fam>_alpha_filtration.png`` - H0 and H1 barcode, persistence diagram and
  Betti curves of the value-normalized superlevel filtration, one row per value
* ``<fam>_alpha_barcodes_betti.png`` - H0 and H1 barcodes (value) and beta_1
  vs top-k (rank) for every value
* ``<fam>_alpha_bottleneck.png`` - bottleneck distances between values for
  H0/H1 x value/rank

Usage: ``python pagerank_alpha_tda.py [pagerank|katz]`` (default: both).
Edge weights are ignored throughout.
"""

from pathlib import Path

import gudhi
import figstyle  # noqa: F401  (2x fonts, no suptitles)
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

import compare_centralities_tda as cct
from karate_centrality import unweighted_karate_graph
from tda_centrality import (betti_curve, centrality_simplex_tree, h0_bars_with_vertices,
                            persistence_summary)

import sys

PR_ALPHAS = [0.05, 0.3, 0.5, 0.7, 0.85, 0.99]           # six values, always
KATZ_FRACS = [0.1, 0.3, 0.5, 0.1 * 6.7257, 0.9, 0.99]  # alpha * lambda_1; 4th = the pilot's alpha = 0.1
H0C, H1C = "#257de0", "#7a7a7a"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
CMAP = LinearSegmentedColormap.from_list(
    "b", ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])


def lambda1(G):
    return float(np.max(np.linalg.eigvalsh(nx.to_numpy_array(G, weight=None))))


def family_table(G, fam):
    if fam == "pagerank":
        cols = {f"α = {a:g}": pd.Series(nx.pagerank(G, alpha=a, weight=None, tol=1e-12, max_iter=10000))
                for a in PR_ALPHAS}
    else:
        lam = lambda1(G)
        cols = {f"αλ₁ = {f:.2f}": pd.Series(nx.katz_centrality_numpy(G, alpha=f / lam, weight=None))
                for f in KATZ_FRACS}
    return pd.DataFrame(cols).sort_index()


def references(G, fam):
    deg = pd.Series(dict(G.degree()), dtype=float)
    if fam == "pagerank":
        return {"Degree (α → 1 limit)": deg}, deg
    eig = pd.Series(nx.eigenvector_centrality_numpy(G, weight=None)).abs()
    return {"Degree (α → 0 limit)": deg, "Eigenvector (α → 1/λ₁ limit)": eig}, (deg, eig)


def style(ax):
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, length=0)


def plot_heatmap(G, df, path, fam):
    club = nx.get_node_attributes(nx.karate_club_graph(), "club")
    deg = pd.Series(dict(G.degree()))
    order = sorted(G, key=lambda v: (club[v] != "Mr. Hi", -deg[v], v))
    refs, _ = references(G, fam)
    rhod = df.corrwith(deg, method="spearman")
    if fam == "pagerank":
        labels = [f"{m}  (ρ_deg = {rhod[m]:.2f})" for m in df.columns]
    else:
        eig = refs["Eigenvector (α → 1/λ₁ limit)"]
        rhoe = df.corrwith(eig, method="spearman")
        labels = [f"{m}  (ρ_deg = {rhod[m]:.2f}, ρ_eig = {rhoe[m]:.2f})" for m in df.columns]
    rows = list(df.columns) + list(refs)
    data = pd.concat([df] + [r.rename(k) for k, r in refs.items()], axis=1).loc[order, rows]
    data = (data - data.min()) / (data.max() - data.min())
    labels = labels + list(refs)

    fig, ax = plt.subplots(figsize=(20, 8))
    im = ax.imshow(data.T.values, cmap=CMAP, aspect="auto", vmin=0, vmax=1)
    ax.set_xticks([x - 0.5 for x in range(1, len(order))], minor=True)
    ax.set_yticks([y - 0.5 for y in range(1, len(rows))], minor=True)
    ax.grid(which="minor", color="white", linewidth=1.5)
    ax.tick_params(which="minor", length=0)
    ax.set_yticks(range(len(rows)), labels, fontsize=10)
    ax.set_xticks(range(len(order)), [str(n) for n in order], fontsize=8.5, rotation=90)
    ax.tick_params(length=0, colors=INK2)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.axhline(len(df.columns) - 0.5, color="white", lw=5)
    n_hi = sum(club[v] == "Mr. Hi" for v in G)
    ax.axvline(n_hi - 0.5, color=INK, linewidth=1.8)
    ax.text(n_hi / 2 - 0.5, -0.75, "Mr. Hi faction", ha="center", va="bottom", color=INK2, fontsize=10.5)
    ax.text(n_hi + (len(order) - n_hi) / 2 - 0.5, -0.75, "Officer faction", ha="center",
            va="bottom", color=INK2, fontsize=10.5)
    ax.set_xlabel("Node (sorted by degree within faction)", color=INK2)
    cb = fig.colorbar(im, ax=ax, orientation="vertical", fraction=0.015, pad=0.01, ticks=[0, 1])
    cb.ax.set_yticklabels(["lowest", "highest"])
    cb.outline.set_visible(False)
    if fam == "pagerank":
        ttl = "PageRank by node and teleportation parameter, scaled per row"
        sub = "α = probability of following an edge; ρ_deg = Spearman correlation with degree"
    else:
        ttl = "Katz centrality by node and attenuation parameter, scaled per row"
        sub = ("α λ₁ = attenuation as a fraction of its upper limit 1/λ₁ (λ₁ = 6.73); "
               "ρ = Spearman correlation with degree and with eigenvector centrality")
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def draw_filtration_row(axes, G, values, label, xlo, short, first=False):
    """Value-normalized superlevel filtration: H0 barcode, diagram, Betti curves."""
    st = centrality_simplex_tree(G, values, superlevel=True)
    iv, pairs = persistence_summary(st)
    # gudhi works with -c; plot in centrality units c / max c
    hi_, lo_ = 1.0, xlo
    pad = 0.04
    inf_x = lo_ - pad                                   # where infinite bars end

    ax = axes[0]
    bars = [b for b in h0_bars_with_vertices(st, pairs) if b[2] > b[1]]
    for i, (v, b, d) in enumerate(bars):
        end = inf_x if np.isinf(d) else -d
        ax.plot([-b, end], [i, i], color=H0C, lw=3, solid_capstyle="round")
        if np.isinf(d):
            ax.annotate("", xy=(inf_x - 0.6 * pad, i), xytext=(inf_x, i),
                        arrowprops=dict(arrowstyle="->", color=H0C, lw=1.5))
    h1 = np.sort(-iv.get(1, np.empty((0, 2)))[:, 0])[::-1]
    ys = len(bars) + 0.5 + np.arange(len(h1)) * 0.06
    for yy, bb in zip(ys, h1):
        ax.plot([bb, inf_x], [yy, yy], color=H1C, lw=0.8, solid_capstyle="butt")
    if len(h1):
        ax.annotate("", xy=(inf_x - 0.6 * pad, ys.mean()), xytext=(inf_x, ys.mean()),
                    arrowprops=dict(arrowstyle="->", color=H1C, lw=1.3))
    ticks = list(range(len(bars))) + ([ys.mean()] if len(h1) else [])
    labs = [f"H₀ node {v}" for v, _, _ in bars] + ([f"H₁ · {len(h1)}"] if len(h1) else [])
    ax.set_yticks(ticks, labs, fontsize=9)
    for t in ax.get_yticklabels():
        if t.get_text().startswith("H₁"):
            t.set_color(H1C)
    ax.set_ylim((ys[-1] if len(h1) else len(bars)) + 0.3, -0.6)
    ax.set_xlim(hi_ + pad, inf_x - 1.5 * pad)
    ax.set_title(f"{label}: barcode", loc="left", fontsize=11)
    ax.set_xlabel(f"{short} / max →")

    ax = axes[1]
    ax.plot([hi_ + pad, inf_x], [hi_ + pad, inf_x], color=INK2, lw=1, ls="--")
    ax.axhline(inf_x, color=GRID, lw=1)
    for d, color, marker in ((0, H0C, "o"), (1, H1C, "s")):
        x = iv.get(d, np.empty((0, 2)))
        if len(x) == 0:
            continue
        births = -x[:, 0]
        deaths = np.where(np.isinf(x[:, 1]), inf_x, -x[:, 1])
        ax.scatter(births, deaths, s=55, color=color, marker=marker, edgecolors="white",
                   linewidths=1.2, alpha=0.85, label=f"H{d} ({len(x)} classes)", zorder=3)
    ax.set_xlim(hi_ + pad, inf_x - pad)
    ax.set_ylim(hi_ + pad, inf_x - 2 * pad)
    ax.text(hi_ + pad, inf_x, " ∞", va="top", color=INK2, fontsize=10)
    ax.set_xlabel("Birth")
    ax.set_ylabel("Death")
    if first:
        ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(-0.05, 1.12), ncol=2, labelcolor=INK2, fontsize=9,
                  handletextpad=0.1, columnspacing=0.6)
    ax.set_title("diagram", loc="left", fontsize=11.5)

    ax = axes[2]
    t = np.linspace(-(hi_ + pad), -(lo_ - pad), 600)
    for d, color in ((0, H0C), (1, H1C)):
        y = betti_curve(iv.get(d, np.empty((0, 2))), t)
        ax.step(-t, y, where="post", color=color, lw=2, label=f"β{d}")
    ax.set_xlim(hi_ + pad, lo_ - pad)
    ax.set_ylim(0, 47)
    ax.set_xlabel(f"{short} / max →")
    ax.set_ylabel("Betti number")
    if first:
        ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(-0.05, 1.12), ncol=2, labelcolor=INK2, fontsize=9)
    ax.set_title("Betti curves", loc="left", fontsize=11.5)
    for ax in axes:
        style(ax)
        ax.xaxis.label.set_color(INK2)
        ax.yaxis.label.set_color(INK2)


def plot_filtration(G, df, path, fam):
    M = list(df.columns)
    fig, axes = plt.subplots(len(M), 3, figsize=(19, 5.0 * len(M)),
                             gridspec_kw=dict(width_ratios=[1.25, 1, 1.1], hspace=0.75, wspace=0.4))
    xlo = min((df[m] / df[m].max()).min() for m in M)
    short = "PageRank" if fam == "pagerank" else "Katz"
    for k, (row, m) in enumerate(zip(axes, M)):
        c = df[m]
        draw_filtration_row(row, G, (c / c.max()).to_dict(), m, xlo, short, first=(k == 0))
    what = "teleportation" if fam == "pagerank" else "attenuation"
    fig.suptitle(f"{short} superlevel filtration at six values of the {what} parameter",
                 x=0.06, ha="left", fontsize=15, y=0.905)
    fig.savefig(path, dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def run(fam):
    G = unweighted_karate_graph()
    df = family_table(G, fam)
    M = list(df.columns)
    cct.LAB.update({m: m for m in M})
    res = cct.diagrams(G, df)

    refs, _ = references(G, fam)
    print(f"\n######## {fam} ########")
    for k, r in refs.items():
        print(f"Spearman with {k}:", df.corrwith(r, method="spearman").round(3).to_dict())
    print("Spearman between values:\n", df.corr(method="spearman").round(3).to_string())
    for m in M:
        c = df[m]
        r = c.sort_values(ascending=False).index.tolist()
        print(f"{m}: max/min = {c.max() / c.min():.2f}, top-6 {r[:6]}, "
              f"H0 bars {[(u, round(b, 3), round(d, 3)) for u, b, d in res[m]['bars'][:2]]}, "
              f"junction {res[m]['junction']}, H1 births (value) "
              f"{np.round(np.sort(-res[m]['value'][1][:, 0])[[0, -1]], 3)}, "
              f"beta1 at k=5,10,15,20: {res[m]['beta1'][[4, 9, 14, 19]]}")

    B = {}
    for norm in ("value", "rank"):
        for dim in (0, 1):
            B[(norm, dim)] = np.array([[gudhi.bottleneck_distance(res[a][norm][dim], res[b][norm][dim])
                                        for b in M] for a in M])
            B[(norm, dim)][B[(norm, dim)] < 1e-12] = 0.0
            print(f"\nBottleneck H{dim}, {norm}:\n", np.array2string(B[(norm, dim)], precision=3))

    out = Path("figures")
    out.mkdir(exist_ok=True)
    short = "PageRank" if fam == "pagerank" else "Katz"
    what = "teleportation" if fam == "pagerank" else "attenuation"
    plot_heatmap(G, df, out / f"{fam}_alpha_heatmap.png", fam)
    plot_filtration(G, df, out / f"{fam}_alpha_filtration.png", fam)
    cct.plot_barcodes_betti(res, M, out / f"{fam}_alpha_barcodes_betti.png",
                            title=f"{short} superlevel filtrations across the {what} parameter",
                            btitle="(b) Cycles among the top-k nodes (each value in blue, the others in gray)")
    cct.plot_bottleneck(B, M, out / f"{fam}_alpha_bottleneck.png",
                        title=f"Bottleneck distance between {short} persistence diagrams, by pair of parameter values")


if __name__ == "__main__":
    for fam in (sys.argv[1:] or ["pagerank", "katz"]):
        run(fam)
    print("\nSaved figures to", Path("figures").resolve())
