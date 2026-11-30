"""Toy illustration of a parameter-axis bifiltration: PageRank on the 12-node toy graph.

Grid of induced subgraphs X(t, alpha) = {v : w(v; alpha)/g(alpha) >= t} on the tight scale
(see multiparam_tda.py): rows = the six PageRank alphas, columns = thresholds t (decreasing
to the right). Sets grow to the right and downward. Writes figures/toy_bifiltration_grid.png.
"""
from pathlib import Path

import figstyle  # noqa: F401  (2x fonts, no suptitles)
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

import multiparam_tda as mp
from toy_compare_tda import NAMES, toy_graph

COMP = ["#257de0", "#8a5cd1", "#1baf7a"]


def main(ts=(2.4, 1.8, 1.3, 1.0, 0.8)):
    G = toy_graph()
    nodes = sorted(G)
    pos = nx.kamada_kawai_layout(G)
    _, W = mp.resolvent(G, "pagerank")
    C, _ = mp.tight(W)
    fig, axes = plt.subplots(6, len(ts), figsize=(3.9 * len(ts), 3.9 * 6), gridspec_kw=dict(hspace=0.45, wspace=0.05))
    for i in range(6):
        for j, t in enumerate(ts):
            ax = axes[i, j]
            a = C[:, i] >= t
            comps = mp._components(G, nodes, a)
            hub = NAMES.index("i")
            col = {v: (COMP[1] if hub in cc else COMP[0]) for cc in comps for v in cc}
            b0, b1 = mp.betti(G, nodes, a)
            surv = ""
            if i < 5 and b0 >= 2:
                surv = "\n↓ stays split" if mp.h0_rank(G, nodes, a, C[:, i + 1] >= t) >= 2 else "\n↓ merges"
            nx.draw_networkx_edges(G, pos, ax=ax, edge_color="#e3e3e3", width=0.8)
            nx.draw_networkx_edges(G.subgraph(col), pos, ax=ax, edge_color="#444444", width=1.6)
            rest = [v for v in G if v not in col]
            nx.draw_networkx_nodes(G, pos, nodelist=rest, ax=ax, node_size=80, node_color="white",
                                   edgecolors="#c4c4c4", linewidths=0.8)
            nx.draw_networkx_nodes(G, pos, nodelist=list(col), ax=ax, node_size=420,
                                   node_color=[col[v] for v in col], edgecolors="white", linewidths=1)
            nx.draw_networkx_labels(G, pos, labels={v: NAMES[v] for v in col}, ax=ax, font_size=7,
                                    font_color="white")
            ax.set_title(f"β₀ = {b0}, β₁ = {b1}{surv}", fontsize=8.5, loc="left",
                         color="#191919" if b0 < 2 else "#8a5cd1")
            ax.set_axis_off()
            if j == 0:
                ax.text(-0.12, 0.5, f"τ = {1 - float(mp.PLAB['pagerank'][i]):.2g}", transform=ax.transAxes, rotation=90,
                        ha="right", va="center", fontsize=11)
            if i == 0:
                ax.text(0.5, 1.62, f"t = {t:g}", transform=ax.transAxes, ha="center", fontsize=11)
    fig.suptitle("A bifiltration on the toy graph: PageRank superlevel sets X(t, α) on the tight scale "
                 "(threshold t decreases →, teleportation τ decreases ↓; sets grow both ways)",
                 x=0.01, ha="left", fontsize=12, y=1.0)
    fig.tight_layout()
    out = Path("figures") / "toy_bifiltration_grid.png"
    fig.savefig(out, dpi=200, facecolor="white", bbox_inches="tight")
    print(C.max(axis=0).round(2), [round(float(x), 2) for x in np.sort(C[:, 0])[::-1][:4]])


if __name__ == "__main__":
    main()
