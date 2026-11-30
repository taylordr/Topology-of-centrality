"""Zigzag filtration between two centrality filtrations.

For measures X (hub-type) and Y (bridge-type) on the same graph, let X_k and Y_k
be the top-k sets (rank axis, ties enter together). The zigzag

    X_1 ⊆ X_1 ∪ Y_1 ⊇ Y_1 ⊆ Y_1 ∪ X_2 ⊇ X_2 ⊆ X_2 ∪ Y_2 ⊇ Y_2 ⊆ ...

alternates between the two filtrations as k grows. Zigzag persistence
(Carlsson & de Silva, 2010; computed with Dionysus) follows each component and
cycle across the alternation: a bar that covers both X- and Y-steps is a feature
the two measures share; a bar that lives only on X-steps (or Y-steps) is seen by
one measure only.

Writes ``figures/toy_zigzag.png`` (degree vs betweenness on the running example)
and ``figures/florence_zigzag.png`` (eigenvector vs betweenness on Florence).
"""
from pathlib import Path

import dionysus as dn
import figstyle  # noqa: F401  (2x fonts, no suptitles)
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

import compare_centralities_tda as cct
import network_compare_tda as ncd
from direction_tda import rank_filtration
from toy_compare_tda import NAMES, toy_graph

BLUE, PURPLE, ORANGE, GREEN, GRAY, INK, INK2 = "#257de0", "#8a5cd1", "#f47230", "#1baf7a", "#7a7a7a", "#191919", "#666666"
XC, YC, SC = "#257de0", "#f47230", "#191919"


def sequence(G, cx, cy):
    """List of (label, kind, node set) for the zigzag; kind in {'X', 'U', 'Y'}."""
    fx, fy = rank_filtration(G, cx, True), rank_filtration(G, cy, True)
    n = G.number_of_nodes()
    seq = []
    started = False
    for k in range(1, n + 1):
        q = k / n + 1e-9
        X = {v for v in G if fx[v] <= q}
        Y = {v for v in G if fy[v] <= q}
        if not (X and Y):                       # start once both top sets are non-empty
            continue
        if started:
            seq.append((f"Y{k - 1}∪X{k}", "U", Yprev | X))
        seq.append((f"X{k}", "X", X))
        seq.append((f"X{k}∪Y{k}", "U", X | Y))
        seq.append((f"Y{k}", "Y", Y))
        Yprev = Y
        started = True
    return seq


def zigzag(G, seq):
    """Zigzag persistence of the induced subgraphs. Complex i lives at time i."""
    simplices = [(v,) for v in G] + [tuple(sorted(e)) for e in G.edges()]
    member = []
    for s in simplices:
        member.append([all(v in S for v in s) for _, _, S in seq])
    times, entry = [], {}
    for j, (s, m) in enumerate(zip(simplices, member)):
        t, prev = [], False
        eps = 1e-4 * j
        for i, cur in enumerate(m):
            if cur != prev:
                if cur:                          # enters between i-1 and i: vertices first
                    tv = (i - 0.6 if len(s) == 1 else i - 0.5) + eps
                    if len(s) == 1:
                        entry[round(tv, 6)] = s[0]
                else:                            # leaves: edges first
                    tv = (i - 0.5 if len(s) == 2 else i - 0.4) + eps
                t.append(tv)
                prev = cur
        times.append(t)
    f = dn.Filtration([list(s) for s in simplices])
    idx = {tuple(sorted(s)): j for j, s in enumerate(simplices)}
    tt = [times[idx[tuple(sorted(list(s)))]] for s in f]
    zz, dgms, cells = dn.zigzag_homology_persistence(f, tt)
    out = {0: [], 1: []}
    for dim in (0, 1):
        if dim >= len(dgms):
            continue
        for p in dgms[dim]:
            b = int(np.ceil(p.birth))
            dth = len(seq) if np.isinf(p.death) else int(np.ceil(p.death))
            if dth <= b:
                continue                          # born and killed within one transition
            gen = entry.get(round(p.birth, 6)) if dim == 0 else None
            out[dim].append((b, dth, gen))      # alive on complexes b, ..., dth - 1
    return out


def classify(seq, bar):
    b, dth, _ = bar
    kinds = {seq[i][1] for i in range(b, dth)}
    if "X" in kinds and "Y" in kinds:
        return "shared"
    if "X" in kinds:
        return "X only"
    if "Y" in kinds:
        return "Y only"
    return "union only"


def draw_zigzag(ax, seq, bars, names, xl, yl, title, label_from=0):
    col = {"shared": SC, "X only": XC, "Y only": YC, "union only": GRAY}
    y = 0
    for dim in (0, 1):
        for b, dth, gen in sorted(bars[dim], key=lambda x: (x[0], -x[1])):
            c = classify(seq, (b, dth, gen))
            ax.plot([b - 0.35, dth - 0.65], [y, y], color=col[c], lw=3.2 if dim == 0 else 1.4,
                    solid_capstyle="butt", alpha=1 if dim == 0 else 0.85)
            if dim == 0 and gen is not None and names is not None:
                ax.text(b - 0.35, y - 0.3, names[gen], fontsize=7.5, color=INK2)
            y += 1.7 if dim == 0 else 0.55
        if dim == 0:
            y += 0.6
    ticks = [i for i, s in enumerate(seq) if s[1] != "U"]
    ax.set_xticks(ticks)
    ax.set_xticklabels([s[0] for i, s in enumerate(seq) if s[1] != "U"], fontsize=6.5, rotation=90)
    for i, s in enumerate(seq):
        if s[1] == "X":
            ax.axvspan(i - 0.5, i + 0.5, color=XC, alpha=0.06, lw=0)
        elif s[1] == "Y":
            ax.axvspan(i - 0.5, i + 0.5, color=YC, alpha=0.06, lw=0)
    ax.set_xlim(label_from - 0.5, len(seq) - 0.5)
    ax.set_ylim(y + 0.2, -1.4)
    ax.set_yticks([])
    for k, c in (("shared by both", SC), (f"{xl} only", XC), (f"{yl} only", YC), ("unions only", GRAY)):
        ax.plot([], [], color=c, lw=3, label=k)
    ax.legend(frameon=False, fontsize=8, loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=4,
              handlelength=1.2, columnspacing=1.0)
    ax.set_title(title, loc="left", fontsize=10.5)
    cct.style(ax)
    ax.grid(False)


def draw_triple(axes, G, pos, seq, i0, names, first=False):
    for ax, i in zip(axes, range(i0, i0 + 3)):
        lab, kind, S = seq[i]
        H = G.subgraph(S)
        c = {"X": XC, "Y": YC, "U": "#555555"}[kind]
        nx.draw_networkx_edges(G, pos, ax=ax, edge_color="#ececec", width=0.8)
        nx.draw_networkx_edges(H, pos, ax=ax, edge_color="#444444", width=1.4)
        nx.draw_networkx_nodes(G, pos, nodelist=[v for v in G if v not in S], ax=ax, node_size=80,
                               node_color="white", edgecolors="#c4c4c4", linewidths=0.7)
        nx.draw_networkx_nodes(G, pos, nodelist=list(S), ax=ax, node_size=480, node_color=c, edgecolors="white")
        if max(len(str(x)) for x in names.values()) <= 2:
            nx.draw_networkx_labels(G, pos, labels={v: names[v] for v in S}, ax=ax, font_size=7, font_color="white")
        else:
            for v in S:
                ax.text(pos[v][0], pos[v][1] + 0.1, names[v], ha="center", va="bottom", fontsize=7, color=INK)
        comps = nx.number_connected_components(H)
        b1 = H.number_of_edges() - H.number_of_nodes() + comps
        ax.set_title(("(a) " if first and i == i0 else "") + f"{lab}\nβ₀ = {comps}, β₁ = {b1}", fontsize=9.5, loc="left")
        ax.set_axis_off()
        ax.margins(0.12)


def summary(seq, bars, names=None):
    rows = []
    for dim in (0, 1):
        for bar in bars[dim]:
            rows.append(dict(dim=dim, kind=classify(seq, bar), birth=seq[bar[0]][0],
                             death=seq[bar[1]][0] if bar[1] < len(seq) else "end",
                             gen=names[bar[2]] if (bar[2] is not None and names is not None) else None))
    return pd.DataFrame(rows)


def toy(path):
    G = toy_graph()
    names = {v: NAMES[v] for v in G}
    pos = nx.kamada_kawai_layout(G)
    cx = pd.Series(dict(G.degree()), dtype=float)
    cy = pd.Series(nx.betweenness_centrality(G))
    seq = sequence(G, cx, cy)
    bars = zigzag(G, seq)
    fig = plt.figure(figsize=(18, 21))
    gs = fig.add_gridspec(3, 3, height_ratios=[1, 1, 1.5], hspace=0.3, wspace=0.08)
    # show the steps around k = 3: X3, X3 ∪ Y3, Y3, Y3 ∪ X4, X4, ...
    i0 = [i for i, s in enumerate(seq) if s[0] == "X2"][0]
    axes = [fig.add_subplot(gs[j // 3, j % 3]) for j in range(6)]
    draw_triple(axes[:3], G, pos, seq, i0, names, first=True)
    draw_triple(axes[3:], G, pos, seq, i0 + 3, names)
    ax = fig.add_subplot(gs[2, :])
    draw_zigzag(ax, seq, bars, names, "degree", "betweenness",
                "(b) Zigzag barcode")
    fig.savefig(path, dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return seq, bars, summary(seq, bars, names)


def florence(path):
    G, nm = ncd.load("florentine")
    names = dict(enumerate(nm))
    pos = nx.kamada_kawai_layout(G)
    cx = pd.Series(nx.eigenvector_centrality_numpy(G))
    cy = pd.Series(nx.betweenness_centrality(G))
    seq = sequence(G, cx, cy)
    bars = zigzag(G, seq)
    fig = plt.figure(figsize=(18, 21))
    gs = fig.add_gridspec(3, 3, height_ratios=[1, 1, 1.5], hspace=0.3, wspace=0.08)
    i0 = [i for i, s in enumerate(seq) if s[0] == "X2"][0]
    axes = [fig.add_subplot(gs[j // 3, j % 3]) for j in range(6)]
    draw_triple(axes[:3], G, pos, seq, i0, names, first=True)
    draw_triple(axes[3:], G, pos, seq, i0 + 3, names)
    ax = fig.add_subplot(gs[2, :])
    draw_zigzag(ax, seq, bars, names, "eigenvector", "betweenness",
                "(b) Zigzag barcode")
    fig.savefig(path, dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return seq, bars, summary(seq, bars, names)


if __name__ == "__main__":
    out = Path("figures")
    pd.set_option("display.width", 200)
    for fn, p in ((toy, "toy_zigzag.png"), (florence, "florence_zigzag.png")):
        seq, bars, S = fn(out / p)
        print(f"\n### {p}: {len(seq)} steps")
        print(S.to_string())
        print(S.groupby(["dim", "kind"]).size())
