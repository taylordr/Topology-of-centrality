"""Persistent homology of a monotone filtration, step by step on the running example.

The filtration function is degree: each node gets its degree (an integer) and each
edge gets the smaller degree of its two endpoints, so an edge enters when its
second endpoint does. The superlevel filtration adds nodes from degree 5 down to 1.

Writes to ``figures/``:

* ``tutorial_filtration.png`` - (a) node and edge values, (b) the simplex tree that
  stores the filtration, (c) the subgraphs at k = 5, ..., 1 with the generators of
  the components (H0) and of the cycles (H1) born at each step
* ``tutorial_barcode.png``    - (a) the barcode with births, deaths and lifetimes,
  (b) the persistence diagram
"""
from pathlib import Path

import figstyle  # noqa: F401  (2x fonts, no suptitles)
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from matplotlib.patches import FancyBboxPatch

import compare_centralities_tda as cct
from toy_compare_tda import NAMES, toy_graph

BLUE, PURPLE, ORANGE, GREEN, GRAY, INK, INK2 = "#257de0", "#8a5cd1", "#f47230", "#1baf7a", "#7a7a7a", "#191919", "#666666"
CYC = ["#f47230", "#1baf7a", "#c2185b", "#00838f", "#8a5cd1", "#6d4c41"]


def filtration(G):
    deg = dict(G.degree())
    ev = {tuple(sorted(e)): min(deg[e[0]], deg[e[1]]) for e in G.edges()}
    return deg, ev


def persistence(G, deg, ev):
    """Superlevel persistence by hand (union-find), recording generators.
    Returns H0 bars (birth node, birth, death, junction node) and H1 bars (birth, cycle edges)."""
    parent, birth, root_birth = {}, {}, {}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    forest = nx.Graph()
    h0, h1 = [], []
    for k in sorted(set(deg.values()), reverse=True):
        new = sorted([v for v in G if deg[v] == k])
        for v in new:
            parent[v] = v
            root_birth[v] = (k, v)
            forest.add_node(v)
        for e in sorted([e for e, val in ev.items() if val == k]):
            u, w = e
            ru, rw = find(u), find(w)
            if ru == rw:
                path = nx.shortest_path(forest, u, w)
                cyc = [tuple(sorted(p)) for p in zip(path, path[1:])] + [e]
                h1.append((k, cyc))
            else:
                # elder rule: the component born later dies; ties broken by node label
                old, young = sorted([ru, rw], key=lambda r: (-root_birth[r][0], NAMES[root_birth[r][1]]))
                bk, bv = root_birth[young]
                junction = min(e, key=lambda x: deg[x])   # the endpoint that entered last
                h0.append((bv, bk, k, junction))
                parent[young] = old
                forest.add_edge(u, w)
    # surviving component
    roots = {find(v) for v in G}
    for r in roots:
        bk, bv = root_birth[r]
        h0.append((bv, bk, None, None))
    h0 = [b for b in h0 if b[2] is None or b[2] < b[1]]      # drop zero-length bars
    return h0, h1


def plot_filtration(path):
    G = toy_graph()
    deg, ev = filtration(G)
    pos = nx.kamada_kawai_layout(G)
    h0, h1 = persistence(G, deg, ev)
    fig = plt.figure(figsize=(20, 22))
    gs = fig.add_gridspec(3, 5, height_ratios=[1.3, 1, 1.15], hspace=0.22, wspace=0.08)

    # (a) values
    ax = fig.add_subplot(gs[0, 0:2])
    nx.draw_networkx_edges(G, pos, ax=ax, edge_color="#9a9a9a", width=1.4)
    nx.draw_networkx_edge_labels(G, pos, edge_labels={e: ev[tuple(sorted(e))] for e in G.edges()}, ax=ax,
                                 font_size=8, font_color=ORANGE, rotate=False,
                                 bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none"))
    nx.draw_networkx_nodes(G, pos, ax=ax, node_size=1900, node_color=BLUE, edgecolors="white")
    nx.draw_networkx_labels(G, pos, labels={v: f"{NAMES[v]}\n{deg[v]}" for v in G}, ax=ax, font_size=8,
                            font_color="white")
    ax.set_title("(a) Filtration values\nnode: degree; edge: smaller end",
                 loc="left", fontsize=11)
    ax.set_axis_off()
    ax.margins(0.12)

    # (b) simplex tree
    ax = fig.add_subplot(gs[0, 2:5])
    order = list(range(len(NAMES)))
    xs = {v: i for i, v in enumerate(order)}
    ax.text(len(order) / 2 - 0.5, 2.0, "∅ (root)", ha="center", va="center", fontsize=10,
            bbox=dict(boxstyle="round", fc="#f0f0f0", ec="#bbbbbb"))
    for v in order:
        ax.plot([len(order) / 2 - 0.5, xs[v]], [1.85, 1.15], color="#bbbbbb", lw=0.8)
        ax.text(xs[v], 1.0, f"{NAMES[v]}\n{deg[v]}", ha="center", va="center", fontsize=9, color="white",
                bbox=dict(boxstyle="round", fc=BLUE, ec="none"))
        kids = sorted(w for w in G[v] if w > v)
        for j, w in enumerate(kids):
            y = 0.05 - 0.8 * j
            ax.plot([xs[v], xs[v]], [0.82, y + 0.12], color="#bbbbbb", lw=0.8)
            ax.text(xs[v], y, f"{NAMES[v]}{NAMES[w]}\n{ev[(v, w)]}", ha="center", va="center", fontsize=8,
                    color=INK, bbox=dict(boxstyle="round", fc="#fde3d6", ec="none"))
    ax.set_xlim(-0.7, len(order) - 0.3)
    ax.set_ylim(-2.6, 2.3)
    ax.set_axis_off()
    ax.set_title("(b) Simplex tree\nedges stored under their first vertex",
                 loc="left", fontsize=11)

    # (c) snapshots
    for i, k in enumerate([5, 4, 3, 2, 1]):
        ax = fig.add_subplot(gs[1, i])
        present = [v for v in G if deg[v] >= k]
        H = G.subgraph(present)
        comps = sorted(nx.connected_components(H), key=lambda c: -max(deg[v] for v in c))
        nx.draw_networkx_edges(G, pos, ax=ax, edge_color="#ececec", width=0.8)
        nx.draw_networkx_edges(H, pos, ax=ax, edge_color="#555555", width=1.4)
        for j, (kb, cyc) in enumerate([c for c in h1 if c[0] == k]):
            nx.draw_networkx_edges(G, pos, edgelist=cyc, ax=ax, edge_color=CYC[j % len(CYC)], width=3.2)
        rest = [v for v in G if v not in present]
        nx.draw_networkx_nodes(G, pos, nodelist=rest, ax=ax, node_size=90, node_color="white",
                               edgecolors="#c4c4c4", linewidths=0.8)
        nx.draw_networkx_nodes(G, pos, nodelist=present, ax=ax, node_size=560, node_color=BLUE,
                               edgecolors="white")
        gens = [bv for bv, bk, d, j in h0 if bk >= k and (d is None or d < k)]
        nx.draw_networkx_nodes(G, pos, nodelist=gens, ax=ax, node_size=1100, node_color="none",
                               edgecolors=INK, linewidths=2.2)
        nx.draw_networkx_labels(G, pos, labels={v: NAMES[v] for v in present}, ax=ax, font_size=7.5,
                                font_color="white")
        b1 = H.number_of_edges() - H.number_of_nodes() + len(comps)
        newc = len([c for c in h1 if c[0] == k])
        ax.set_title(("(c) " if i == 0 else "") + f"k = {k}\nβ₀ = {len(comps)}, β₁ = {b1}",
                     fontsize=10, loc="left")
        ax.margins(0.1)
        ax.set_axis_off()
    sub = gs[2, :].subgridspec(1, 2, width_ratios=[1.55, 1], wspace=0.18)
    draw_barcode(fig.add_subplot(sub[0, 0]), h0, h1)
    draw_diagram(fig.add_subplot(sub[0, 1]), h0, h1)
    fig.savefig(path, dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return h0, h1


def draw_barcode(ax, h0, h1, label="(d)"):
    y = 0
    end = 0.3
    for bv, bk, d, j in sorted(h0, key=lambda b: -b[1]):
        dd = end if d is None else d
        ax.plot([bk, dd], [y, y], color=BLUE, lw=4, solid_capstyle="round")
        if d is None:
            ax.annotate("", xy=(0.1, y), xytext=(0.35, y), arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.6))
            ax.text(bk, y - 0.3, f"H₀: born at {NAMES[bv]} (k = {bk}), never dies", fontsize=9, color=INK2)
        else:
            ax.text(bk, y - 0.3, f"H₀: born at {NAMES[bv]} (k = {bk}), dies at k = {d} ({NAMES[j]} enters);"
                                 f" lifetime {bk - d}", fontsize=9, color=INK2)
        y += 1.2
    for j, (bk, cyc) in enumerate(sorted(h1, key=lambda c: -c[0])):
        ax.plot([bk, end], [y, y], color=GRAY, lw=2)
        ax.annotate("", xy=(0.1, y), xytext=(0.35, y), arrowprops=dict(arrowstyle="->", color=GRAY, lw=1.2))
        nodes = sorted({NAMES[v] for e in cyc for v in e})
        ax.text(bk, y - 0.3, f"H₁: cycle {'–'.join(nodes)} born at k = {bk}", fontsize=8.5, color=INK2)
        y += 0.95
    ax.set_xlim(5.4, 0.05)
    ax.set_ylim(y, -0.9)
    ax.set_yticks([])
    ax.set_xticks([5, 4, 3, 2, 1])
    ax.set_xlabel("threshold k (degree ≥ k), decreasing →")
    ax.set_title(f"{label} Barcode: each bar runs from birth to death", loc="left", fontsize=11)
    cct.style(ax)


def draw_diagram(ax, h0, h1, label="(e)"):
    ax.plot([0, 5.5], [0, 5.5], color="#cccccc", lw=1)
    inf_y = -0.4
    ax.axhline(inf_y, color="#cccccc", lw=1, ls="--")
    ax.text(5.4, inf_y - 0.15, "never dies (essential)", ha="left", va="bottom", fontsize=9, color=INK2)
    for bv, bk, d, j in h0:
        dd = inf_y if d is None else d
        ax.scatter([bk], [dd], s=110, color=BLUE, zorder=3, edgecolors="white")
        ax.text(bk - 0.15, dd + 0.05, NAMES[bv], fontsize=10, color=BLUE, ha="left", va="top")
    births = [bk for bk, _ in h1]
    for bk in sorted(set(births)):
        c = births.count(bk)
        ax.scatter([bk], [inf_y], s=70 + 30 * c, color=GRAY, marker="s", zorder=3, edgecolors="white")
        ax.text(bk, inf_y + 0.25, str(c), fontsize=9, color=GRAY, ha="center", va="top")
    ax.set_xlim(5.5, 0.5)
    ax.set_ylim(5.5, -1.4)
    ax.set_yticks([0, 1, 2, 3, 4, 5])
    ax.set_xlabel("birth (k)")
    ax.set_ylabel("death (k)")
    ax.scatter([], [], color=BLUE, label="H₀ (component)")
    ax.scatter([], [], color=GRAY, marker="s", label="H₁ (cycles; count)")
    ax.legend(frameon=False, loc="lower right")
    ax.set_title(f"{label} Persistence diagram", loc="left", fontsize=11)
    cct.style(ax)


if __name__ == "__main__":
    out = Path("figures")
    h0, h1 = plot_filtration(out / "tutorial_filtration.png")
    print("H0:", [(NAMES[b], k, d, NAMES[j] if j is not None else None) for b, k, d, j in h0])
    print("H1:", [(k, sorted({NAMES[v] for e in c for v in e})) for k, c in h1])
