"""Visualize centrality measures for the karate club network.

Produces two figures in ``figures/``:

* ``karate_centrality_networks.png`` - one network panel per measure, nodes
  sized and shaded by that measure (min-max scaled within the panel).
  Circles are Mr. Hi's faction, squares the Officer's.
* ``karate_centrality_heatmap.png`` - measures x nodes, each row min-max
  scaled, nodes grouped by faction and sorted by degree.
"""

from pathlib import Path

import numpy as np
import figstyle  # noqa: F401  (2x fonts, no suptitles)
import matplotlib.pyplot as plt
import networkx as nx
from matplotlib.colors import LinearSegmentedColormap

from karate_centrality import compute_karate_centralities, unweighted_karate_graph

# Single-hue sequential ramp (light -> dark blue) and neutral chart inks.
BLUE_RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
CMAP = LinearSegmentedColormap.from_list("blue_seq", BLUE_RAMP)
INK = "#191919"
INK_2 = "#666666"
EDGE = "#d0d0d0"

LABELS = {
    "degree": "Degree",
    "betweenness": "Betweenness",
    "closeness": "Closeness",
    "eigenvector": "Eigenvector",
    "pagerank": "PageRank",
    "katz": "Katz",
    "kshell": "k-shell",
    "subgraph": "Subgraph",
    "current_flow_betweenness": "Current-flow betw.",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "text.color": INK,
    "axes.labelcolor": INK_2,
    "xtick.color": INK_2,
    "ytick.color": INK_2,
    "axes.edgecolor": EDGE,
})


def _minmax(s):
    return (s - s.min()) / (s.max() - s.min())


def plot_networks(G, df, path):
    pos = nx.kamada_kawai_layout(G)
    measures = list(LABELS)
    fig, axes = plt.subplots(3, 4, figsize=(20, 15.5))
    hi = [n for n in G if df.loc[n, "club"] == "Mr. Hi"]
    off = [n for n in G if df.loc[n, "club"] != "Mr. Hi"]

    for ax, m in zip(axes.flat, measures):
        scaled = _minmax(df[m])
        nx.draw_networkx_edges(G, pos, ax=ax, edge_color=EDGE, width=0.8)
        for nodes, shape in ((hi, "o"), (off, "s")):
            nx.draw_networkx_nodes(
                G, pos, nodelist=nodes, ax=ax, node_shape=shape,
                node_color=[scaled[n] for n in nodes], cmap=CMAP, vmin=0, vmax=1,
                node_size=[90 + 1000 * scaled[n] for n in nodes],
                edgecolors="white", linewidths=1.5,
            )
        top = df[m].nlargest(3).index
        nx.draw_networkx_labels(
            G, pos, labels={n: str(n) for n in top}, ax=ax,
            font_size=7.5, font_color="white", font_weight="bold",
        )
        ax.set_title(LABELS[m], fontsize=13, color=INK, loc="left")
        ax.axis("off")

    for extra in list(axes.flat)[len(measures):]:
        extra.axis("off")
    # Last panel: legend for shape and color.
    ax = axes.flat[-1]
    ax.axis("off")
    ax.scatter([], [], marker="o", s=120, color=BLUE_RAMP[4], label="Mr. Hi faction")
    ax.scatter([], [], marker="s", s=120, color=BLUE_RAMP[4], label="Officer faction")
    ax.legend(loc="upper left", frameon=False, fontsize=11, labelcolor=INK_2, bbox_to_anchor=(0.0, 1.0))
    sm = plt.cm.ScalarMappable(cmap=CMAP)
    cax = ax.inset_axes([0.05, 0.3, 0.9, 0.07])
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal", ticks=[0, 1])
    cb.ax.set_xticklabels(["lowest", "highest"])
    cb.outline.set_visible(False)
    cax.set_title("Centrality (scaled)", fontsize=10, color=INK_2, loc="left")
    ax.text(0.05, 0.12, "Size and shade: the measure.\nTop 3 nodes labeled.", fontsize=9.5, color=INK_2,
            transform=ax.transAxes, va="top")

    fig.suptitle("Karate club: who is central depends on how you measure it",
                 x=0.02, ha="left", fontsize=16, color=INK)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)


def rank_pca_order(df, anchor="eigenvector"):
    """One-dimensional ordering of the centralities from their node rankings.

    Each measure is turned into its vector of node ranks (ties get the average
    rank), standardized to mean 0 and variance 1. For standardized rank vectors
    the squared Euclidean distance between two measures is 2n(1 - rho), where
    rho is their Spearman correlation, so the 1 - rho distance matrix is exactly
    the geometry of these vectors. Projecting the measures onto the first
    principal component of the vectors (equivalently, classical MDS of the
    distance matrix) gives the best one-dimensional ordering.

    Returns the measures sorted by their first-principal-component score, the
    scores, and the fraction of variance that component explains. The sign is
    fixed so that ``anchor`` has a positive score.
    """
    measures = list(LABELS)
    R = df[measures].rank().to_numpy()
    sd = R.std(axis=0)
    Z = (R - R.mean(axis=0)) / np.where(sd > 0, sd, 1.0)   # a constant measure gets all-zero ranks
    X = Z.T - Z.T.mean(axis=0)          # one row per measure
    U, s, _ = np.linalg.svd(X, full_matrices=False)
    pc1 = U[:, 0] * s[0]
    if pc1[measures.index(anchor)] < 0:
        pc1 = -pc1
    scores = dict(zip(measures, pc1))
    explained = s[0] ** 2 / np.sum(s ** 2)
    return sorted(measures, key=scores.get), scores, explained


def plot_heatmap(df, path):
    """Measures x nodes: one row per measure, one column per node."""
    measures, scores, explained = rank_pca_order(df)
    order = (df.assign(_hi=df["club"] == "Mr. Hi")
               .sort_values(["_hi", "degree"], ascending=[False, False]).index)
    data = df.loc[order, measures].apply(_minmax).T      # rows = measures

    fig, ax = plt.subplots(figsize=(20, 7.5))
    im = ax.imshow(data.values, cmap=CMAP, aspect="auto", vmin=0, vmax=1)
    ax.set_xticks([x - 0.5 for x in range(1, len(order))], minor=True)
    ax.set_yticks([y - 0.5 for y in range(1, len(measures))], minor=True)
    ax.grid(which="minor", color="white", linewidth=1.5)
    ax.tick_params(which="minor", length=0)
    ax.set_yticks(range(len(measures)), [f"{LABELS[m]} ({scores[m]:+.2f})" for m in measures],
                  fontsize=10)
    ax.set_xticks(range(len(order)), [str(n) for n in order], fontsize=8.5, rotation=90)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)

    n_hi = int((df["club"] == "Mr. Hi").sum())
    ax.axvline(n_hi - 0.5, color=INK, linewidth=1.8)
    ax.text(n_hi / 2 - 0.5, -0.75, "Mr. Hi faction", ha="center", va="bottom",
            color=INK_2, fontsize=10.5)
    ax.text(n_hi + (len(order) - n_hi) / 2 - 0.5, -0.75, "Officer faction", ha="center",
            va="bottom", color=INK_2, fontsize=10.5)
    ax.set_xlabel("Node (sorted by degree within faction)")

    cb = fig.colorbar(im, ax=ax, orientation="vertical", fraction=0.015, pad=0.01, ticks=[0, 1])
    cb.ax.set_yticklabels(["lowest", "highest"])
    cb.outline.set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    out = Path("figures")
    out.mkdir(exist_ok=True)
    G = unweighted_karate_graph()
    df = compute_karate_centralities(G)
    plot_networks(G, df, out / "karate_centrality_networks.png")
    plot_heatmap(df, out / "karate_centrality_heatmap.png")
    print("Saved figures to", out.resolve())
