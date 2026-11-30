"""Compare the nine centralities by persistent homology on the 12-node toy graph.

The toy graph of ``plot_toy_degree_kcore.py``: a dense core (a, b, c, d, e),
a four-node ring d-f-g-h, and a hub i with three leaves (j, k, l). This repeats
the karate-club comparison (heatmap, H0 barcodes and beta_1 curves, bottleneck
distance matrices) on a graph small enough to check by hand.

Produces in ``figures/``:

* ``toy_centrality_heatmap.png``     - the graph drawn once per measure, and measures x nodes
                                       (each row min-max scaled)
* ``toy_barcodes_betti.png``         - H0 barcodes (value) and beta_1 vs top-k (rank)
* ``toy_bottleneck_matrices.png``    - bottleneck distances, H0/H1 x value/rank
"""

from pathlib import Path

import gudhi
import figstyle  # noqa: F401  (2x fonts, no suptitles)
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

import compare_centralities_tda as cct
from karate_centrality import compute_karate_centralities
from plot_centrality import CMAP, INK, INK_2, LABELS, rank_pca_order

NAMES = "abcdefghijkl"
EDGES = [("a", "b"), ("a", "c"), ("a", "d"), ("b", "c"), ("b", "d"), ("c", "d"), ("e", "a"),
         ("e", "b"), ("e", "c"), ("d", "f"), ("f", "g"), ("g", "h"), ("h", "d"), ("g", "i"),
         ("i", "j"), ("i", "k"), ("i", "l")]


def toy_graph():
    """Integer-labeled toy graph (gudhi needs integer vertices); NAMES[v] is the letter."""
    G = nx.Graph()
    G.add_nodes_from(range(len(NAMES)))
    G.add_edges_from((NAMES.index(u), NAMES.index(v)) for u, v in EDGES)
    return G


def plot_heatmap(df, path):
    measures, scores, explained = rank_pca_order(df)
    deg = df["degree"]
    order = sorted(df.index, key=lambda v: (-deg[v], v))
    raw = df.loc[order, measures].T
    data = raw.sub(raw.min(axis=1), axis=0).div(raw.max(axis=1) - raw.min(axis=1), axis=0)

    fig = plt.figure(figsize=(19, 24))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.55, 0.75], hspace=0.12)
    gnet = gs[0].subgridspec(3, 3, hspace=0.18, wspace=0.04)
    # (a) the network drawn once per measure, in the order of the heatmap rows
    G = toy_graph()
    pos = nx.kamada_kawai_layout(G)
    for i, m in enumerate(measures):
        axn = fig.add_subplot(gnet[i // 3, i % 3])
        c = df[m]
        sc = (c - c.min()) / (c.max() - c.min()) if c.max() > c.min() else c * 0 + 1
        nx.draw_networkx_edges(G, pos, ax=axn, edge_color="#c8c8c8", width=1.4)
        nx.draw_networkx_nodes(G, pos, ax=axn, node_color=[sc[v] for v in G], cmap=CMAP, vmin=0, vmax=1,
                               node_size=[220 + 1300 * sc[v] for v in G], edgecolors="white", linewidths=1.5)
        for v in G:
            axn.text(*pos[v], NAMES[v], ha="center", va="center", fontsize=8 if sc[v] > 0.25 else 6.5,
                     color="white" if sc[v] > 0.55 else INK, style="italic")
        axn.set_title(("(a) " if i == 0 else "") + LABELS[m], loc="left", fontsize=11)
        axn.set_axis_off()
        axn.margins(0.1)
    ax = fig.add_subplot(gs[1])
    im = ax.imshow(data.values, cmap=CMAP, aspect="auto", vmin=0, vmax=1)
    ax.set_xticks([x - 0.5 for x in range(1, len(order))], minor=True)
    ax.set_yticks([y - 0.5 for y in range(1, len(measures))], minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", length=0)
    ax.set_yticks(range(len(measures)), [f"{LABELS[m]} ({scores[m]:+.2f})" for m in measures],
                  fontsize=10)
    ax.set_xticks(range(len(order)), [NAMES[v] for v in order], fontsize=11, style="italic")
    ax.tick_params(length=0, colors=INK_2)
    for sp in ax.spines.values():
        sp.set_visible(False)
    # rank of each node within each measure (1 = most central; ties share the best rank)
    for r, m in enumerate(measures):
        rk = raw.loc[m].rank(ascending=False, method="min").astype(int)
        for c, v in enumerate(order):
            ax.text(c, r, str(rk[v]), ha="center", va="center", fontsize=9,
                    color="white" if data.iloc[r, c] > 0.55 else INK)
    ax.set_xlabel("Node (sorted by degree); number = rank", color=INK_2)
    cb = fig.colorbar(im, ax=ax, orientation="vertical", fraction=0.02, pad=0.01, ticks=[0, 1])
    cb.ax.set_yticklabels(["lowest", "highest"])
    cb.outline.set_visible(False)
    ax.set_title("(b) Centrality by node, scaled per measure", loc="left", fontsize=11)
    fig.savefig(path, dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    G = toy_graph()
    df = compute_karate_centralities(G)
    M = list(df.columns)
    res = cct.diagrams(G, df)

    named = df.copy()
    named.index = [NAMES[v] for v in df.index]
    print(named.round(3).to_string())
    print("\nSpearman:\n", df.corr(method="spearman").round(2).to_string())
    for m in M:
        print(f"{m:26s} H0 bars {[(NAMES[u], round(b, 3), round(d, 3)) for u, b, d in res[m]['bars']]}"
              f"  junction {[NAMES[u] for u in res[m]['junction']]}  beta1(k) {res[m]['beta1'].tolist()}")

    B = {}
    for norm in ("value", "rank"):
        for dim in (0, 1):
            B[(norm, dim)] = np.array([[gudhi.bottleneck_distance(res[a][norm][dim], res[b][norm][dim])
                                        for b in M] for a in M])
            print(f"\nBottleneck H{dim}, {norm}:\n", np.array2string(B[(norm, dim)], precision=3))

    def top_set(m):
        c = df[m]
        return "nodes " + ", ".join(NAMES[v] for v in c.index[np.isclose(c, c.max())])

    out = Path("figures")
    out.mkdir(exist_ok=True)
    plot_heatmap(df, out / "toy_centrality_heatmap.png")
    cct.plot_barcodes_betti(res, M, out / "toy_barcodes_betti.png",
                            title="Superlevel filtrations of nine centralities on the toy graph",
                            nodename=lambda v: f"node {NAMES[v]}", single=top_set,
                            ymax=6.6, yticks=(0, 2, 4, 6), xticks=(1, 4, 8, 12))
    cct.plot_bottleneck(B, M, out / "toy_bottleneck_matrices.png",
                        title="Toy graph: bottleneck distance between persistence diagrams, by pair of centralities")
    print("\nSaved figures to", out.resolve())
