"""Figures for the running example (the 12-node toy graph) used throughout the paper.

Writes to ``figures/``:

* ``running_example.png``    - the toy graph and its top-five nodes under eigenvector
                               centrality, degree and betweenness: same size, three shapes
* ``toy_normalization.png``  - H0 and H1 barcodes of degree and betweenness under value
                               and rank normalization: same pairs, different bar lengths
"""
from pathlib import Path

import figstyle  # noqa: F401  (2x fonts, no suptitles)
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from matplotlib.patches import Ellipse

import compare_centralities_tda as cct
from direction_tda import diagram
from karate_centrality import compute_karate_centralities
from plot_centrality import INK, INK_2, LABELS
from toy_compare_tda import NAMES, toy_graph

BLUE, PURPLE, ORANGE, H1C = "#257de0", "#8a5cd1", "#f47230", "#7a7a7a"


def measures(G):
    a = 0.6726 / float(np.max(np.linalg.eigvalsh(nx.to_numpy_array(G))))
    return compute_karate_centralities(G, katz_alpha=a)


def draw_base(ax, G, pos):
    nx.draw_networkx_edges(G, pos, ax=ax, edge_color="#e3e3e3", width=1.0)
    nx.draw_networkx_nodes(G, pos, ax=ax, node_size=160, node_color="white", edgecolors="#bdbdbd",
                           linewidths=0.9)


def running_example(path):
    G = toy_graph()
    pos = nx.kamada_kawai_layout(G)
    df = measures(G)
    fig, axes = plt.subplots(1, 4, figsize=(26, 7.2), gridspec_kw=dict(wspace=0.05, width_ratios=[1.25, 1, 1, 1]))
    # (a) the graph and its parts
    ax = axes[0]
    nx.draw_networkx_edges(G, pos, ax=ax, edge_color="#555555", width=1.3)
    nx.draw_networkx_nodes(G, pos, ax=ax, node_size=950, node_color=BLUE, edgecolors="white", linewidths=1.2)
    nx.draw_networkx_labels(G, pos, labels={v: NAMES[v] for v in G}, ax=ax, font_color="white", font_size=10)
    P = {NAMES[v]: pos[v] for v in G}
    for members, label, dy in ((("a", "b", "c", "d", "e"), "dense core", 0.0),
                               (("d", "f", "g", "h"), "ring", 0.0),
                               (("i", "j", "k", "l"), "hub and leaves", 0.0)):
        xy = np.array([P[m] for m in members])
        c = xy.mean(axis=0)
        w, h = np.ptp(xy[:, 0]) + 0.42, np.ptp(xy[:, 1]) + 0.36
        ax.add_patch(Ellipse(c, w, h, fill=False, ls="--", lw=1.0, ec=INK_2))
        if label == "hub and leaves":
            ax.text(c[0], c[1] - h / 2 - 0.04, label, fontsize=9.5, color=INK_2, va="top", ha="center")
        else:
            ax.text(c[0] + w / 2 + 0.02, c[1] + dy, label, fontsize=9.5, color=INK_2, va="center")
    ax.set_title("(a) The network:\n12 nodes, 17 edges", loc="left", fontsize=11)
    ax.set_axis_off()
    ax.margins(0.08)
    # (b-d) top five under three measures
    for ax, m, lab in zip(axes[1:], ("betweenness", "degree", "eigenvector"), "bcd"):
        s = df[m].sort_values(ascending=False, kind="stable")
        top = list(s.index[:5])
        H = G.subgraph(top)
        comps = sorted(nx.connected_components(H), key=len, reverse=True)
        col = {v: [BLUE, PURPLE, ORANGE][k % 3] for k, cc in enumerate(comps) for v in cc}
        b1 = H.number_of_edges() - H.number_of_nodes() + len(comps)
        draw_base(ax, G, pos)
        nx.draw_networkx_edges(H, pos, ax=ax, edge_color="#333333", width=2.0)
        nx.draw_networkx_nodes(G, pos, nodelist=top, ax=ax, node_size=950, node_color=[col[v] for v in top],
                               edgecolors="white", linewidths=1.2)
        nx.draw_networkx_labels(G, pos, labels={v: NAMES[v] for v in top}, ax=ax, font_color="white",
                                font_size=10)
        nc = f"{len(comps)} component" + ("s" if len(comps) != 1 else "")
        ny = f"{b1} cycle" + ("s" if b1 != 1 else "")
        ax.set_title(f"({lab}) Top five, {LABELS[m].lower()}\n{nc}, {ny}", loc="left", fontsize=11)
        ax.set_axis_off()
        ax.margins(0.12)
    fig.suptitle("Same number of important nodes, three different shapes", x=0.01, ha="left", fontsize=14,
                 y=1.02)
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def toy_normalization(path):
    G = toy_graph()
    df = measures(G)
    n = G.number_of_nodes()
    fig, axes = plt.subplots(2, 2, figsize=(15, 10.5))
    for r, m in enumerate(("degree", "betweenness")):
        c = df[m]
        for k, norm in enumerate(("value", "rank")):
            ax = axes[r, k]
            if norm == "value":
                f = {v: -c[v] / c.max() for v in G}                 # superlevel of c / max c
            else:
                f = {v: int((c >= c[v] - 1e-12).sum()) / n for v in G}   # fraction present when v enters
            iv, bars = diagram(G, f)
            sgn = -1 if norm == "value" else 1
            lo = min(f.values())
            end = 0.02 if norm == "value" else 1.04
            y = 0
            for v, b, d, j in bars:
                dd = end if not np.isfinite(d) else d
                ax.plot([sgn * b, sgn * dd], [y, y], color=BLUE, lw=3, solid_capstyle="round")
                txt = f"born at {NAMES[v]}" + (f", merged by {NAMES[j]}" if j is not None else "")
                ax.text(sgn * b, y - 0.2, txt, fontsize=8, color=INK_2, va="bottom")
                y += 0.6
            for b, d in sorted(iv[1].tolist()):
                ax.plot([sgn * b, sgn * end], [y, y], color=H1C, lw=1.4)
                y += 0.3
            ax.set_ylim(y + 0.2, -0.7)
            ax.set_yticks([])
            if norm == "value":
                ax.set_xlim(1.05, -0.02)
                ax.set_xlabel(f"{LABELS[m]} / max (decreasing →)", fontsize=9)
            else:
                ax.set_xlim(0, 1.05)
                ax.set_xlabel("fraction of nodes present (increasing →)", fontsize=9)
            cct.style(ax)
            ax.set_title(f"{LABELS[m]}, {norm} normalization\n{len(bars)} H₀ (blue), {len(iv[1])} H₁ (gray)",
                         loc="left", fontsize=11)
    fig.suptitle("Normalization changes bar lengths, not which nodes start and merge the bars",
                 x=0.01, ha="left", fontsize=14, y=1.0)
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    out = Path("figures")
    out.mkdir(exist_ok=True)
    running_example(out / "running_example.png")
    toy_normalization(out / "toy_normalization.png")
    print("Saved figures to", out.resolve())
