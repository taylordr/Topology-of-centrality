"""What H0 and H1 features mean: three toy networks, a hub-type measure (degree)
and a bridge-type measure (betweenness), each filtered top-first and bottom-first.

Each panel draws the network with nodes shaded by when they enter (dark = early),
rings the node that starts each H0 bar, fills the junction nodes that merge bars in
orange, and draws the H0 (blue) and H1 (gray) barcode underneath on the rank axis.

Writes ``figures/toy_features.png`` and prints the bars.
"""
from pathlib import Path

import figstyle  # noqa: F401  (2x fonts, no suptitles)
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from direction_tda import diagram, rank_filtration
from toy_compare_tda import NAMES, toy_graph

BLUE, ORANGE, GRAY, INK, INK2 = "#257de0", "#f47230", "#7a7a7a", "#191919", "#666666"
SHADE = LinearSegmentedColormap.from_list("s", ["#0e3d7e", "#6aabf1", "#e8f1fc"])


def barbell():
    G = nx.barbell_graph(5, 2)          # two K5 joined by a path through two nodes
    return nx.convert_node_labels_to_integers(G), "Barbell: two 5-cliques and a 2-node bridge"


def ring_of_cliques():
    G = nx.ring_of_cliques(4, 4)        # four K4, consecutive cliques joined by one edge
    return nx.convert_node_labels_to_integers(G), "Ring of cliques: four 4-cliques in a ring"


def toys():
    G = toy_graph()
    return [(G, {v: NAMES[v] for v in G}, "Running example"),
            (*barbell()[:1], None, barbell()[1]),
            (*ring_of_cliques()[:1], None, ring_of_cliques()[1])]


def panel(fig, spec, G, names, pos, c, top, title, rowtitle=None):
    sub = spec.subgridspec(2, 1, height_ratios=[1.5, 1], hspace=0.08)
    ax = fig.add_subplot(sub[0])
    f = rank_filtration(G, c, top=top)
    iv, bars = diagram(G, f)
    births = [b[0] for b in bars]
    juncs = [b[3] for b in bars if b[3] is not None]
    nx.draw_networkx_edges(G, pos, ax=ax, edge_color="#bdbdbd", width=0.9)
    order = np.array([f[v] for v in G])
    nx.draw_networkx_nodes(G, pos, ax=ax, node_size=300, node_color=[SHADE(x) for x in order],
                           edgecolors="white", linewidths=0.6)
    nx.draw_networkx_nodes(G, pos, nodelist=sorted(set(juncs)), ax=ax, node_size=380, node_color=ORANGE,
                           edgecolors="white")
    nx.draw_networkx_nodes(G, pos, nodelist=births, ax=ax, node_size=750, node_color="none",
                           edgecolors=INK, linewidths=1.8)
    if names:
        nx.draw_networkx_labels(G, pos, labels=names, ax=ax, font_size=6.5, font_color="white")
    ax.set_title(title, fontsize=9.5, loc="left")
    if rowtitle:
        ax.text(0.0, 1.42, rowtitle, transform=ax.transAxes, fontsize=13, color=INK, weight="bold")
    ax.set_axis_off()
    ax.margins(0.08)
    ax = fig.add_subplot(sub[1])
    y = 0
    for v, b, d, j in sorted(bars, key=lambda x: x[1]):
        ax.plot([b, 1.02 if not np.isfinite(d) else d], [y, y], color=BLUE, lw=2.4, solid_capstyle="round")
        y += 1
    h1 = sorted(iv[1][:, 0]) if len(iv[1]) else []
    for b in h1:
        ax.plot([b, 1.02], [y, y], color=GRAY, lw=1.2)
        y += 0.6
    ax.set_xlim(0, 1.04)
    ax.set_ylim(y + 0.3, -0.8)
    ax.set_yticks([])
    ax.tick_params(labelsize=7, colors=INK2, length=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#dddddd")
    ax.set_xlabel("fraction present", fontsize=7.5, color=INK2, labelpad=1)
    ax.set_xticks([0, 0.5, 1])
    med = np.median(h1) if len(h1) else np.nan
    return dict(h0=len(bars), births=births, juncs=juncs, h1_median=med)


def main(path, top=True):
    """One direction: rows are degree (hub-type) and betweenness (bridge-type), columns the three toys."""
    rows = toys()
    fig = plt.figure(figsize=(19, 14))
    gs = fig.add_gridspec(2, len(rows), hspace=0.32, wspace=0.15)
    out = []
    for c, (G, names, title) in enumerate(rows):
        pos = nx.kamada_kawai_layout(G)
        df = pd.DataFrame({"degree": pd.Series(dict(G.degree())),
                           "betweenness": pd.Series(nx.betweenness_centrality(G))})
        short = title.split(":")[0]
        for r, m in enumerate(("degree", "betweenness")):
            lab = f"({'abc'[c] if r == 0 else 'def'[c]}) {short}\n" \
                  f"{'degree (hub-type)' if m == 'degree' else 'betweenness (bridge-type)'}"
            res = panel(fig, gs[r, c], G, names, pos, df[m], top, lab)
            nm = (lambda v: names[v]) if names else (lambda v: v)
            out.append((title, m, top, res["h0"], [nm(v) for v in res["births"]], sorted({nm(v) for v in res["juncs"]}),
                        round(res["h1_median"], 2)))
    fig.savefig(path, dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    for o in out:
        print(o)


if __name__ == "__main__":
    main(Path("figures") / "toy_features.png", top=True)
    main(Path("figures") / "toy_features_bottom.png", top=False)
