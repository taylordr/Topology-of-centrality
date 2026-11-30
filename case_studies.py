"""Section 4 case studies (superlevel filtrations), one multi-panel figure each.

* ``case_karate_degree.png``     - 4.1 karate club, degree: two rival centres and the junction node
* ``case_florence_hub_bridge.png`` - 4.2 Florentine families, eigenvector (hub-type) vs
                                   betweenness (bridge-type)
* ``case_lesmis_pagerank.png``   - 4.3 Les Misérables, PageRank across six teleportation
                                   probabilities tau = 1 - alpha

Section 4.4 (sampled betweenness on a spatial network) is ``betweenness_sampling_tda.py``.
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
import network_compare_tda as ncd
from direction_tda import diagram, rank_filtration
from karate_centrality import unweighted_karate_graph

BLUE, PURPLE, ORANGE, GREEN, GRAY, INK, INK2 = "#257de0", "#8a5cd1", "#f47230", "#1baf7a", "#7a7a7a", "#191919", "#666666"
COMP = [BLUE, PURPLE, GREEN, "#c2185b"]
RAMP = LinearSegmentedColormap.from_list("r", ["#cce3fd", "#6aabf1", "#2370cd", "#0e3d7e"])
TAUS = [0.95, 0.7, 0.5, 0.3, 0.15, 0.01]          # teleportation probability tau = 1 - alpha


def draw_set(ax, G, pos, present, names=None, sizes=None, label_all=False, title="", anchor=None):
    H = G.subgraph(present)
    comps = sorted(nx.connected_components(H), key=lambda c: (anchor not in c, -len(c)))
    col = {v: COMP[i % len(COMP)] for i, c in enumerate(comps) for v in c}
    nx.draw_networkx_edges(G, pos, ax=ax, edge_color="#e6e6e6", width=0.7)
    nx.draw_networkx_edges(H, pos, ax=ax, edge_color="#444444", width=1.4)
    rest = [v for v in G if v not in col]
    nx.draw_networkx_nodes(G, pos, nodelist=rest, ax=ax, node_size=35, node_color="white",
                           edgecolors="#c4c4c4", linewidths=0.7)
    s = [sizes[v] if sizes else 160 for v in col]
    nx.draw_networkx_nodes(G, pos, nodelist=list(col), ax=ax, node_size=s, node_color=[col[v] for v in col],
                           edgecolors="white", linewidths=1)
    if names is not None:
        lab = {v: names[v] for v in (G if label_all else col)}
        nx.draw_networkx_labels(G, pos, labels=lab, ax=ax, font_size=7, font_color=INK)
    b1 = H.number_of_edges() - H.number_of_nodes() + len(comps)
    ax.set_title(f"{title}\n{len(comps)} component{'s' if len(comps) != 1 else ''}, {b1} cycle{'s' if b1 != 1 else ''}",
                 loc="left", fontsize=10)
    ax.set_axis_off()
    ax.margins(0.06)


def draw_barcode(ax, iv, bars, names, x_end, xlabel, flip=False, title="", h1_cap=300):
    y = 0
    for v, b, d, j in sorted(bars, key=lambda x: x[1]):
        bb, dd = (-b, (-d if np.isfinite(d) else x_end)) if flip else (b, d if np.isfinite(d) else x_end)
        ax.plot([bb, dd], [y, y], color=BLUE, lw=3, solid_capstyle="round")
        txt = f"born at {names[v]}" + (f", merged by {names[j]}" if j is not None else "")
        ax.text(bb, y - 0.25, txt, fontsize=8, color=INK2)
        y += 0.9
    h1 = np.sort(iv[1][:, 0]) if len(iv[1]) else np.array([])
    h1 = -h1 if flip else h1
    ys = y + np.linspace(0, max(1.5, 0.08 * len(h1)), len(h1)) if len(h1) else []
    for yy, b in zip(ys, sorted(h1, reverse=flip)):
        ax.plot([b, x_end], [yy, yy], color=GRAY, lw=0.9 if len(h1) > 20 else 1.4)
    ax.set_ylim((ys[-1] if len(h1) else y) + 0.4, -0.8)
    ax.set_yticks([])
    ax.set_xlabel(xlabel, fontsize=9)
    ax.set_title(f"{title}: {len(bars)} H₀ (blue), {len(h1)} H₁ (gray)",
                 loc="left", fontsize=10)
    cct.style(ax)


def karate(path):
    G = unweighted_karate_graph()
    deg = dict(G.degree())
    pos = nx.kamada_kawai_layout(G)
    names = {v: str(v) for v in G}
    sizes = {v: 90 + 50 * deg[v] for v in G}
    fig = plt.figure(figsize=(19, 12))
    gs = fig.add_gridspec(2, 4, height_ratios=[1, 0.95], hspace=0.32, wspace=0.12)
    gs2 = gs[1, :].subgridspec(1, 2, wspace=0.32)
    for i, k in enumerate([16, 12, 10, 6]):
        ax = fig.add_subplot(gs[0, i])
        draw_set(ax, G, pos, [v for v in G if deg[v] >= k], names, sizes,
                 title=f"({'abcd'[i]}) degree ≥ {k}", anchor=33)
    iv, bars = diagram(G, {v: -deg[v] for v in G})
    ax = fig.add_subplot(gs2[0, 0])
    draw_barcode(ax, iv, bars, names, x_end=0.5, xlabel="degree threshold k (decreasing →)", flip=True,
                 title="(e) Barcode")
    ax.set_xlim(17.6, 0.3)
    ax.set_xticks([15, 10, 5, 1])
    ax = fig.add_subplot(gs2[0, 1])
    ks = np.arange(17, 0, -1)
    b0 = [nx.number_connected_components(G.subgraph([v for v in G if deg[v] >= k])) if any(deg[v] >= k for v in G) else 0 for k in ks]
    b1 = []
    for k in ks:
        H = G.subgraph([v for v in G if deg[v] >= k])
        b1.append(H.number_of_edges() - H.number_of_nodes() + nx.number_connected_components(H) if len(H) else 0)
    ax.step(ks, b0, where="post", color=BLUE, lw=2, label="β₀ (components)")
    ax2 = ax.twinx()
    ax2.step(ks, b1, where="post", color=GRAY, lw=2, label="β₁ (cycles)")
    ax.set_xlim(17.6, 0.3)
    ax.set_ylim(0, 2.6)
    ax.set_ylabel("β₀", color=BLUE)
    ax2.set_ylabel("β₁", color=GRAY)
    ax.set_xlabel("degree threshold k (decreasing →)", fontsize=9)
    ax.set_xticks([15, 10, 5, 1])
    ax.set_title("(f) Betti curves", loc="left", fontsize=10)
    cct.style(ax)
    ax2.spines["top"].set_visible(False)
    fig.suptitle("Karate club, degree: two rival centres, joined by node 2", x=0.01, ha="left", fontsize=14,
                 y=0.99)
    fig.savefig(path, dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return bars


def florence(path):
    G, nm = ncd.load("florentine")
    names = dict(enumerate(nm))
    pos = nx.kamada_kawai_layout(G)
    meas = {"Eigenvector (hub-type)": pd.Series(nx.eigenvector_centrality_numpy(G)),
            "Betweenness (bridge-type)": pd.Series(nx.betweenness_centrality(G))}
    fig = plt.figure(figsize=(19, 13))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1], hspace=0.28, wspace=0.12)
    out = {}
    for j, (lab, c) in enumerate(meas.items()):
        f = rank_filtration(G, c, True)
        iv, bars = diagram(G, f)
        out[lab] = (iv, bars, c)
        # top set at the threshold where the second component is alive
        _, b2, d2, _ = sorted(bars, key=lambda x: x[1])[1]
        q = (b2 + d2) / 2
        present = [v for v in G if f[v] <= q + 1e-9]
        ax = fig.add_subplot(gs[0, j])
        sizes = {v: 80 + 1500 * (c[v] / c.max()) ** 1.5 for v in G}
        draw_set(ax, G, pos, present, names, sizes, label_all=True,
                 title=f"({'ab'[j]}) {lab}, top {len(present)} of {G.number_of_nodes()}")
        ax = fig.add_subplot(gs[1, j])
        draw_barcode(ax, iv, bars, names, x_end=1.02, xlabel="fraction of families present →",
                     title=f"({'cd'[j]}) {lab.split(' ')[0]}")
        ax.set_xlim(0, 1.04)
    B = {d: gudhi.bottleneck_distance(out["Eigenvector (hub-type)"][0][d], out["Betweenness (bridge-type)"][0][d])
         for d in (0, 1)}
    fig.suptitle("Florentine families: a hub-type and a bridge-type measure agree on the Medici but not on their rival",
                 x=0.01, ha="left", fontsize=14, y=0.995)
    fig.savefig(path, dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return out, B


def pagerank_tau(G, tau):
    return pd.Series(nx.pagerank(G, alpha=1 - tau, weight=None, tol=1e-12, max_iter=10000))


def lesmis(path):
    G, nm = ncd.load("lesmis")
    names = dict(enumerate(nm))
    n = G.number_of_nodes()
    prs = {t: pagerank_tau(G, t) for t in TAUS}
    res = {t: diagram(G, rank_filtration(G, prs[t], True)) for t in TAUS}
    fig = plt.figure(figsize=(19, 23))
    gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 1.1], hspace=0.36, wspace=0.3)
    # (a) bump chart of ranks
    ax = fig.add_subplot(gs[0, 0])
    top = []
    for t in TAUS:
        for v in prs[t].sort_values(ascending=False).index[:5]:
            if v not in top:
                top.append(v)
    ranks = {t: prs[t].rank(ascending=False, method="min") for t in TAUS}
    cols = plt.get_cmap("tab10")
    for i, v in enumerate(top):
        r = [ranks[t][v] for t in TAUS]
        ax.plot(range(len(TAUS)), r, "o-", color=cols(i % 10), lw=2.2, ms=6)
        ax.text(len(TAUS) - 0.85, r[-1] + (0.35 if names[v] == "Javert" else 0), names[v], fontsize=8, va="center", color=cols(i % 10))
    ax.set_xticks(range(len(TAUS)))
    ax.set_xticklabels([f"{t:g}" for t in TAUS])
    ax.set_ylim(12.5, 0.5)
    ax.set_xlim(-0.3, len(TAUS) + 1.3)
    ax.set_ylabel("PageRank rank")
    ax.set_xlabel("teleportation probability τ")
    ax.set_title("(a) The leading characters as τ falls", loc="left", fontsize=10)
    cct.style(ax)
    # (b) H1 birth distributions (barcodes compressed): births per tau
    ax = fig.add_subplot(gs[0, 1])
    for i, t in enumerate(TAUS):
        h1 = np.sort(res[t][0][1][:, 0])
        y0 = i * 1.0
        ax.vlines(h1, y0, y0 + 0.7, color=GRAY, lw=0.9)
        for v, b, d, j in res[t][1]:
            ax.plot([b, 1.0], [y0 + 0.85, y0 + 0.85], color=BLUE, lw=2.5)
        ax.text(-0.02, y0 + 0.4, f"τ = {t:g}", ha="right", va="center", fontsize=9)
    ax.set_xlim(0, 1.01)
    ax.set_ylim(len(TAUS), -0.2)
    ax.set_yticks([])
    ax.set_xlabel("fraction of characters present →")
    ax.set_title("(b) H₀ bar (blue), H₁ births (ticks)", loc="left",
                 fontsize=10)
    cct.style(ax)
    # (c) beta1 curves
    ax = fig.add_subplot(gs[1, 0])
    qs = np.arange(1, n + 1) / n
    shades = plt.get_cmap("viridis")
    for i, t in enumerate(TAUS):
        h1 = np.sort(res[t][0][1][:, 0])
        ax.plot(qs, [(h1 <= q + 1e-9).sum() for q in qs], color=shades(i / (len(TAUS) - 1)), lw=1.8,
                label=f"τ = {t:g}")
    ax.set_xlabel("fraction of characters present")
    ax.set_ylabel("β₁ (cycles)")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.set_title("(c) Cycles among the top characters", loc="left", fontsize=10)
    cct.style(ax)
    # (d) bottleneck matrix H1
    ax = fig.add_subplot(gs[1, 1])
    B = np.array([[gudhi.bottleneck_distance(res[a][0][1], res[b][0][1]) for b in TAUS] for a in TAUS])
    im = ax.imshow(B, cmap=RAMP, vmin=0)
    for a in range(len(TAUS)):
        for b in range(len(TAUS)):
            ax.text(b, a, f"{B[a, b]:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if B[a, b] > 0.6 * B.max() else INK)
    ax.set_xticks(range(len(TAUS)))
    ax.set_yticks(range(len(TAUS)))
    ax.set_xticklabels([f"{t:g}" for t in TAUS])
    ax.set_yticklabels([f"{t:g}" for t in TAUS])
    ax.set_xlabel("τ")
    ax.set_ylabel("τ")
    ax.set_title("(d) H₁ bottleneck distance", loc="left", fontsize=10)
    # (e) top set at q = 0.2 for extreme taus
    pos = nx.kamada_kawai_layout(G)
    ax = fig.add_subplot(gs[2, :])
    k = int(0.2 * n)
    a_set = set(prs[TAUS[0]].sort_values(ascending=False).index[:k])
    b_set = set(prs[TAUS[-1]].sort_values(ascending=False).index[:k])
    nx.draw_networkx_edges(G, pos, ax=ax, edge_color="#e6e6e6", width=0.5)
    for s, col, lab in ((a_set - b_set, ORANGE, f"only τ = {TAUS[0]:g}"), (b_set - a_set, PURPLE, f"only τ = {TAUS[-1]:g}"),
                        (a_set & b_set, BLUE, "both")):
        nx.draw_networkx_nodes(G, pos, nodelist=list(s), ax=ax, node_size=170, node_color=col, label=lab)
    ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(-0.02, 1.0), handletextpad=0.1)
    only = lambda S: ", ".join(sorted(names[v] for v in S))
    ax.text(0.0, -0.02, f"only τ = {TAUS[0]:g}: {only(a_set - b_set)}\nonly τ = {TAUS[-1]:g}: {only(b_set - a_set)}",
            transform=ax.transAxes, fontsize=8, va="top", color=INK2)
    ax.set_title(f"(e) Top {k} characters, extreme τ", loc="left", fontsize=10)
    ax.set_axis_off()
    fig.suptitle("Les Misérables, PageRank across the teleportation probability τ", x=0.01, ha="left",
                 fontsize=14, y=0.99)
    fig.savefig(path, dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    meds = {t: float(np.median(res[t][0][1][:, 0])) for t in TAUS}
    return prs, res, B, meds, a_set, b_set, names


if __name__ == "__main__":
    out = Path("figures")
    bars = karate(out / "case_karate_degree.png")
    print("karate degree bars", bars)
    fl, B = florence(out / "case_florence_hub_bridge.png")
    print("florence bottleneck eig vs btw (rank) H0 %.3f H1 %.3f" % (B[0], B[1]))
    prs, res, Bt, meds, a_set, b_set, names = lesmis(out / "case_lesmis_pagerank.png")
    for t in TAUS:
        print("tau", t, "top5", [names[v] for v in prs[t].sort_values(ascending=False).index[:5]],
              "H0 bars", len(res[t][1]), "median H1 birth %.2f" % meds[t])
    print("H1 bottleneck tau matrix\n", np.round(Bt, 3))
    print("only high tau", sorted(names[v] for v in a_set - b_set), "only low tau", sorted(names[v] for v in b_set - a_set))
