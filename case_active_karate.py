"""Section 5.1, extending Section 4.1: active filtrations of the karate club.

Degree recomputed on the surviving subgraph gives the k-core filtration; its
generalized core number f* is the core number. Katz centrality (fixed alpha)
is also monotone, so its active filtration is the superlevel filtration of a
generalized core number f*_Katz. For each measure the figure compares three
filtrations on the rank axis: static, f* (threshold version), and peeling.

Writes ``figures/case_karate_active.png``.
"""
from pathlib import Path

import gudhi
import figstyle  # noqa: F401  (2x fonts, no suptitles)
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

import compare_centralities_tda as cct
from active_filtration_tda import peel
from direction_tda import diagram, rank_filtration
from karate_centrality import unweighted_karate_graph

BLUE, PURPLE, ORANGE, GRAY, INK, INK2 = "#257de0", "#8a5cd1", "#f47230", "#7a7a7a", "#191919", "#666666"
LEVEL = plt.get_cmap("Blues")


def stack(ax, rows, title):
    y = 0
    for lab, (iv, bars) in rows:
        ax.text(0.0, y - 0.75, lab, ha="left", va="bottom", fontsize=9.5, color=INK, weight="bold")
        for v, b, d, j in sorted(bars, key=lambda x: x[1]):
            ax.plot([b, 1.0 if not np.isfinite(d) else d], [y, y], color=BLUE, lw=3, solid_capstyle="round")
            ax.text(b, y - 0.15, f"{v}" + (f" → {j}" if j is not None else ""), fontsize=7.5, color=INK2, va="bottom")
            y += 0.75
        h1 = np.sort(iv[1][:, 0])
        ax.vlines(h1, y - 0.15, y + 0.45, color=GRAY, lw=1.0)
        y += 1.85
    ax.set_xlim(0, 1.0)
    ax.set_ylim(y - 1.1, -1.3)
    ax.set_yticks([])
    ax.set_xlabel("fraction of nodes present →", fontsize=9)
    ax.set_title(title, loc="left", fontsize=10.5)
    cct.style(ax)


def levels(ax, G, pos, f, title, top_label):
    vals = sorted(set(f.values))
    norm = {v: (i + 1) / len(vals) for i, v in enumerate(vals)}
    nx.draw_networkx_edges(G, pos, ax=ax, edge_color="#dddddd", width=0.7)
    nx.draw_networkx_nodes(G, pos, ax=ax, node_size=430, node_color=[LEVEL(0.15 + 0.8 * norm[f[v]]) for v in G],
                           edgecolors="white")
    top = [v for v in G if f[v] == vals[-1]]
    nx.draw_networkx_nodes(G, pos, nodelist=top, ax=ax, node_size=650, node_color="none", edgecolors=ORANGE,
                           linewidths=2.2)
    nx.draw_networkx_labels(G, pos, labels={v: v for v in G}, ax=ax, font_size=6.5, font_color="white")
    ax.set_title(f"{title}\n{len(vals)} levels; innermost: {len(top)} nodes", loc="left",
                 fontsize=10)
    ax.set_axis_off()


def main(path):
    G = unweighted_karate_graph()
    pos = nx.kamada_kawai_layout(G)
    lam = float(np.max(np.linalg.eigvalsh(nx.to_numpy_array(G))))
    alpha = 0.6726 / lam
    deg = pd.Series(dict(G.degree()), dtype=float)
    A = nx.to_numpy_array(G, nodelist=sorted(G))
    katz = pd.Series(np.linalg.solve(np.eye(len(G)) - alpha * A, np.ones(len(G))), index=sorted(G))
    out = {}
    fig = plt.figure(figsize=(19, 16))
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.15], hspace=0.3, wspace=0.12)
    for r, (name, m, static) in enumerate((("Degree", "degree", deg), ("Katz", "katz", katz))):
        rnd, fstar, inc = peel(G, m, alpha)
        rnd, fstar = rnd.sort_index(), fstar.sort_index()
        rows = []
        for lab, c in ((f"static {name.lower()}", static), (f"f* ({'core number' if m == 'degree' else 'generalized core'})", fstar),
                       ("peeling order", rnd.astype(float))):
            rows.append((lab, diagram(G, rank_filtration(G, c, True))))
        out[m] = dict(rows=rows, fstar=fstar, rnd=rnd, inc=inc,
                      d=[[gudhi.bottleneck_distance(rows[a][1][0][dim], rows[b][1][0][dim]) for dim in (0, 1)]
                         for a, b in ((0, 1), (1, 2), (0, 2))])
        ax = fig.add_subplot(gs[r, 0])
        levels(ax, G, pos, fstar, f"({'ac'[r]}) {name}: f*",
               "the innermost core" if m == "degree" else "the innermost generalized core")
        ax = fig.add_subplot(gs[r, 1])
        stack(ax, rows, f"({'bd'[r]}) {name}: H₀ bars and H₁ births")
    fig.suptitle("Karate club: active filtrations of degree and Katz centrality remove the Officer's rival "
                 "component", x=0.01, ha="left", fontsize=14, y=0.995)
    fig.savefig(path, dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return out


if __name__ == "__main__":
    out = main(Path("figures") / "case_karate_active.png")
    for m, o in out.items():
        top = o["fstar"][o["fstar"] == o["fstar"].max()].index.tolist()
        print(m, "levels f*", o["fstar"].nunique(), "peeling rounds", o["rnd"].nunique(), "increases", o["inc"],
              "innermost", top)
        for lab, (iv, bars) in o["rows"]:
            print("  ", lab, "H0", [(v, round(b, 2), round(d, 2) if np.isfinite(d) else None, j) for v, b, d, j in bars],
                  "H1", len(iv[1]), "median birth %.2f" % np.median(iv[1][:, 0]))
        print("  bottleneck (static,f*) (f*,peel) (static,peel) H0/H1:", np.round(o["d"], 3).tolist())
