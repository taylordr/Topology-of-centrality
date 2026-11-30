"""Compare nine centralities on the karate club by persistent homology.

For each measure (degree, betweenness, closeness, eigenvector, PageRank, Katz,
k-shell, subgraph, current-flow betweenness)
this builds the superlevel filtration of ``tda_centrality.py`` under two
normalizations:

* value: centrality divided by its maximum;
* rank:  node v enters at k/n, k = number of nodes with centrality >= c(v)
  (tied nodes enter together).

It then computes bottleneck distances between the H0 and H1 diagrams of every
pair of measures and compares them with 1 - Spearman rho.

Produces in ``figures/``:

* ``tda_all_barcodes_betti.png`` - H0 barcodes (value) and beta_1 vs top-k (rank)
* ``bottleneck_matrices.png``    - 6x6 bottleneck distance matrices for
  H0/H1 x value/rank
"""

from pathlib import Path

import gudhi
import figstyle  # noqa: F401  (2x fonts, no suptitles)
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import pearsonr

from karate_centrality import compute_karate_centralities, unweighted_karate_graph
from tda_centrality import centrality_simplex_tree, h0_bars_with_vertices, persistence_summary

LAB = dict(degree="Degree", betweenness="Betweenness", closeness="Closeness",
           eigenvector="Eigenvector", pagerank="PageRank", katz="Katz", kshell="k-shell",
           subgraph="Subgraph", current_flow_betweenness="Current-flow betw.")
H0C = "#257de0"
H1C = "#7a7a7a"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
RAMP = LinearSegmentedColormap.from_list(
    "b", ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2})


def diagrams(G, df):
    n = G.number_of_nodes()
    out = {}
    for m in df.columns:
        c = df[m]
        v = (c / c.max()).to_dict()
        st_v = centrality_simplex_tree(G, v)
        iv_v, pairs_v = persistence_summary(st_v)
        k = {u: int((c >= c[u]).sum()) for u in G}
        st_r = centrality_simplex_tree(G, {u: -k[u] / n for u in G})
        iv_r, _ = persistence_summary(st_r)
        bars = [(u, -b, -d) for u, b, d in h0_bars_with_vertices(st_v, pairs_v) if d > b]
        junction = [u for u in G if np.isclose(v[u], bars[1][2])] if len(bars) > 1 else []
        # junction node of every finite H0 bar: the lower-valued endpoint of the edge that kills it
        jn = {}
        for bs, ds in pairs_v:
            if len(bs) == 1 and ds:
                a, b2 = ds
                jn[bs[0]] = a if v[a] <= v[b2] else b2
        bar_junctions = [jn.get(u) for u, _, _ in bars]
        h1k = np.sort(iv_r[1][:, 0]) * n
        beta1 = np.array([(h1k <= kk + 1e-9).sum() for kk in range(1, n + 1)])
        out[m] = dict(value=iv_v, rank=iv_r, bars=bars, junction=junction, bar_junctions=bar_junctions,
                      beta1=beta1)
    return out


def style(ax):
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(length=0)


def plot_barcodes_betti(res, M, path, title="Superlevel filtrations of nine centralities on the karate club",
                        btitle="(b) Cycles among the top-k nodes (each measure in blue, the others in gray)",
                        nodename=lambda u: f"node {u}", single="4-core", ymax=47, yticks=(0, 15, 30, 45),
                        xticks=(1, 10, 20, 34)):
    """(a) H0 and H1 barcodes on value-normalized centrality; (b) beta_1 small multiples."""
    nrow = int(np.ceil(len(M) / 3))
    fig = plt.figure(figsize=(19, 4.0 + 4.3 * nrow))
    gs = fig.add_gridspec(nrow, 5, width_ratios=[1.6, 0.1, 1, 1, 1], wspace=0.42, hspace=0.75)
    ax = fig.add_subplot(gs[:, 0])
    y, yt, yl = 0, [], []
    for m in M:
        bars = res[m]["bars"]
        u1, b1, _ = bars[0]
        ax.plot([b1, -0.02], [y, y], color=H0C, lw=3, solid_capstyle="round")
        ax.annotate("", xy=(-0.06, y), xytext=(-0.02, y), arrowprops=dict(arrowstyle="->", color=H0C, lw=1.5))
        yt.append(y); yl.append(f"{LAB[m]} · H₀ {nodename(u1)}" if len(bars) > 1
                                else f"{LAB[m]} · H₀ {single(m) if callable(single) else single}")
        shown = bars[1:5]
        for j, (u2, b2, d2) in enumerate(shown):
            yy = y + 0.5 * (j + 1)
            ax.plot([b2, d2], [yy, yy], color=H0C, lw=2.6, solid_capstyle="round")
            jl = nodename(res[m]["bar_junctions"][j + 1])
            ax.text(d2 - 0.012, yy, f"merged by {jl}", va="center", fontsize=7.5, color=INK2)
            yt.append(yy); yl.append(f"H₀ {nodename(u2)}")
        if len(bars) > 5:
            ax.text(0.5, y + 0.5 * 5, f"+{len(bars) - 5} more H₀ bars", va="center", fontsize=7.5, color=INK2)
        if len(bars) == 1:
            ax.text(0.5, y + 0.5, "one component from the start", va="center", fontsize=8, color=INK2)
        nh0 = max(1, min(len(bars) - 1, 5))
        y += 0.5 * nh0 - 0.5
        # H1: every cycle of the graph complex is essential; one thin bar per cycle, in a band
        h1 = np.sort(-res[m]["value"][1][:, 0])[::-1]
        y0, y1 = y + 0.75, y + 1.45
        ys = np.linspace(y0, y1, len(h1)) if len(h1) > 1 else [y0]
        if len(h1) <= 300:
            for yy, bb in zip(ys, h1):
                ax.plot([bb, -0.02], [yy, yy], color=H1C, lw=0.7, solid_capstyle="butt")
        else:   # too many bars to draw one by one: fill the region they cover
            ax.fill_betweenx(ys, h1, -0.02, color=H1C, lw=0)
        if len(h1):
            ax.annotate("", xy=(-0.06, (y0 + y1) / 2), xytext=(-0.02, (y0 + y1) / 2),
                        arrowprops=dict(arrowstyle="->", color=H1C, lw=1.2))
        yt.append((y0 + y1) / 2); yl.append(f"H₁ · {len(h1)} cycles")
        y += 2.1
    ax.set_yticks(yt, yl, fontsize=8)
    for t in ax.get_yticklabels():
        if t.get_text().startswith("H₁"):
            t.set_color(H1C)
    ax.set_ylim(y - 0.2, -0.5)
    ax.set_xlim(1.03, -0.08)
    ax.set_xlabel("Centrality / max (decreasing →)")
    ax.set_title("(a) Barcodes", loc="left", fontsize=12)
    style(ax)

    k = np.arange(1, len(res[M[0]]["beta1"]) + 1)
    for i, m in enumerate(M):
        ax = fig.add_subplot(gs[i // 3, 2 + i % 3])
        for other in M:
            if other != m:
                ax.step(k, res[other]["beta1"], where="post", color="#c8c8c8", lw=1)
        ax.step(k, res[m]["beta1"], where="post", color=H0C, lw=2.2)
        ax.set_title(("(b) " if i == 0 else "") + LAB[m], loc="left", fontsize=10.5)
        ax.set_xlim(1, k[-1]); ax.set_ylim(0, ymax)
        ax.set_xticks(list(xticks)); ax.set_yticks(list(yticks))
        if i // 3 == nrow - 1:
            ax.set_xlabel("Top-k nodes kept", fontsize=9)
        if i % 3 == 0:
            ax.set_ylabel("β₁", fontsize=10)
        style(ax)
    fig.suptitle(title, x=0.06, ha="left", fontsize=15, y=1.04)
    fig.savefig(path, dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def plot_bottleneck(B, M, path, title="Bottleneck distance between persistence diagrams, by pair of centralities"):
    fig, axes = plt.subplots(2, 2, figsize=(20, 19), gridspec_kw=dict(hspace=0.42, wspace=0.42))
    T = {("value", 0): "(a) H₀, value-normalized",
         ("rank", 0): "(b) H₀, rank-normalized",
         ("value", 1): "(c) H₁, value-normalized",
         ("rank", 1): "(d) H₁, rank-normalized"}
    n = len(M)
    for (norm, dim), A in B.items():
        ax = axes[dim, 0 if norm == "value" else 1]
        vmax = max(A.max(), 1e-9)
        ax.imshow(A, cmap=RAMP, vmin=0, vmax=vmax)
        ax.set_xticks(range(n), [LAB[m] for m in M], rotation=35, ha="right")
        ax.set_yticks(range(n), [LAB[m] for m in M])
        ax.set_xticks(np.arange(-.5, n), minor=True)
        ax.set_yticks(np.arange(-.5, n), minor=True)
        ax.grid(which="minor", color="white", lw=2)
        ax.tick_params(which="both", length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        for i in range(n):
            for j in range(n):
                if i != j:
                    ax.text(j, i, f"{A[i, j]:.3f}".lstrip("0"), ha="center", va="center", fontsize=7.5,
                            color="white" if A[i, j] > 0.55 * vmax else INK)
        ax.set_title(T[(norm, dim)], loc="left", fontsize=12)
    fig.suptitle(title,
                 x=0.08, ha="left", fontsize=15, y=0.965)
    fig.savefig(path, dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    G = unweighted_karate_graph()
    df = compute_karate_centralities(G).drop(columns="club")
    M = list(df.columns)
    res = diagrams(G, df)

    B = {}
    for norm in ("value", "rank"):
        for dim in (0, 1):
            B[(norm, dim)] = np.array([[gudhi.bottleneck_distance(res[a][norm][dim], res[b][norm][dim])
                                        for b in M] for a in M])
    S = 1 - df.corr(method="spearman").values
    iu = np.triu_indices(len(M), 1)
    for (norm, dim), A in B.items():
        r, p = pearsonr(A[iu], S[iu])
        print(f"\nBottleneck H{dim}, {norm}-normalized (r vs 1-Spearman = {r:.2f}, p = {p:.2f})")
        print(np.array2string(A, precision=3, suppress_small=True))
    for m in M:
        u = res[m]["junction"]
        print(f"{m:12s} junction node {u}, beta1 at k=10: {res[m]['beta1'][9]}")

    out = Path("figures")
    out.mkdir(exist_ok=True)
    plot_barcodes_betti(res, M, out / "tda_all_barcodes_betti.png")
    plot_bottleneck(B, M, out / "bottleneck_matrices.png")
    print("\nSaved figures to", out.resolve())
