"""Top-first versus bottom-first filtrations (superlevel versus sublevel).

For each of the nine measures and each network, the same centrality is filtered
in two directions:

* top-first (superlevel): the most central nodes enter first, as everywhere else
  in the paper;
* bottom-first (sublevel): the least central nodes enter first.

Both are computed on the rank axis q = fraction of nodes present (ties enter
together), so the two directions, and different measures, share one axis.
An edge enters with its later endpoint. Removing the top nodes first gives the
bottom-first filtration read backwards, so it has the same diagram.

Writes to ``figures/``:

* ``toy_direction.png``      - degree on the toy graph: bottom-first sets and the
                               H0/H1 barcodes of both directions
* ``direction_summary.png``  - all networks: H0 bar counts, top-vs-bottom bottleneck
                               distances, and junction nodes of the bottom-first filtration

Usage: ``python direction_tda.py``. Edge weights are ignored.
"""

from collections import Counter
from pathlib import Path

import gudhi
import figstyle  # noqa: F401  (2x fonts, no suptitles)
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

import network_compare_tda as ncd
import compare_centralities_tda as cct
from karate_centrality import compute_karate_centralities, unweighted_karate_graph
from plot_centrality import INK, INK_2, LABELS
from toy_compare_tda import NAMES, toy_graph

M = ["degree", "kshell", "subgraph", "katz", "eigenvector", "pagerank",
     "closeness", "betweenness", "current_flow_betweenness"]
H0C, H1C = "#257de0", "#7a7a7a"
TOPC, BOTC = "#257de0", "#f47230"


def rank_filtration(G, c, top=True):
    """Vertex value = fraction of nodes entered when v enters (ties together)."""
    n = G.number_of_nodes()
    if top:
        k = {u: int((c >= c[u] - 1e-12).sum()) / n for u in G}
    else:
        k = {u: int((c <= c[u] + 1e-12).sum()) / n for u in G}
    return k


def diagram(G, f):
    """Sublevel persistence of vertex function f (edges enter with the later endpoint).
    Returns H0, H1 intervals and, for each finite H0 bar, (birth node, junction node)."""
    st = gudhi.SimplexTree()
    for v in G:
        st.insert([v], f[v])
    for u, v in G.edges():
        st.insert([u, v], max(f[u], f[v]))
    st.compute_persistence(homology_coeff_field=2, persistence_dim_max=True)
    iv = [st.persistence_intervals_in_dimension(d) for d in (0, 1)]
    iv = [x if len(x) else np.empty((0, 2)) for x in iv]
    bars = []
    for bs, ds in st.persistence_pairs():
        if len(bs) != 1:
            continue
        b = st.filtration(bs)
        if ds:
            d = st.filtration(ds)
            if d <= b:
                continue
            a, e = ds
            j = a if f[a] >= f[e] else e          # the endpoint that enters last
            bars.append((bs[0], b, d, j))
        else:
            bars.append((bs[0], b, np.inf, None))
    return iv, sorted(bars, key=lambda x: -(x[2] - x[1]) if np.isfinite(x[2]) else -np.inf)


def finite(iv):
    return iv[np.isfinite(iv[:, 1])] if len(iv) else iv


def analyze(G, names, title, alpha):
    df = compute_karate_centralities(G, katz_alpha=alpha)[M]
    out = {"title": title, "names": names, "G": G, "df": df, "top": {}, "bot": {}}
    for m in M:
        for key, top in (("top", True), ("bot", False)):
            f = rank_filtration(G, df[m], top)
            iv, bars = diagram(G, f)
            out[key][m] = dict(iv=iv, bars=bars, f=f)
    rows = []
    for m in M:
        t, b = out["top"][m], out["bot"][m]
        d0 = gudhi.bottleneck_distance(t["iv"][0], b["iv"][0])
        d1 = gudhi.bottleneck_distance(t["iv"][1], b["iv"][1])
        junc = Counter(j for *_, j in b["bars"] if j is not None)
        tj = Counter(j for *_, j in t["bars"] if j is not None)
        rows.append(dict(measure=m, top_h0=len(t["bars"]), bot_h0=len(b["bars"]),
                         top_h1_birth=float(np.median(t["iv"][1][:, 0])) if len(t["iv"][1]) else np.nan,
                         bot_h1_birth=float(np.median(b["iv"][1][:, 0])) if len(b["iv"][1]) else np.nan,
                         d0=d0, d1=d1,
                         top_junctions=[(names[v], k) for v, k in tj.most_common(3)],
                         bot_junctions=[(names[v], k) for v, k in junc.most_common(3)],
                         top_nodes=[names[v] for v in df[m].nlargest(3).index]))
    out["table"] = pd.DataFrame(rows).set_index("measure")
    iu = np.triu_indices(len(M), 1)
    for key in ("top", "bot"):
        for d in (0, 1):
            B = np.array([[gudhi.bottleneck_distance(out[key][a]["iv"][d], out[key][b]["iv"][d]) for b in M]
                          for a in M])
            out[f"pair_{key}_{d}"] = B
            out[f"mean_{key}_{d}"] = B[iu].mean()
    return out


def bottom_first_cycles(G, deg, names):
    """Cycles born in the sublevel filtration of degree, with one generating cycle each.
    Nodes enter in increasing degree; an edge enters with its later endpoint; an edge whose
    endpoints are already connected closes a cycle (shortest path plus that edge)."""
    H = nx.Graph()
    out = []
    for k in sorted(set(deg.values)):
        new = [v for v in G if deg[v] == k]
        H.add_nodes_from(new)
        for v in sorted(new):
            for u in sorted(G[v]):
                if u in H and not H.has_edge(u, v):
                    if nx.has_path(H, u, v):
                        path = nx.shortest_path(H, u, v)
                        out.append((int(k), sorted(names[w] for w in path)))
                    H.add_edge(u, v)
    return out


def plot_toy(res, path):
    """Degree on the toy graph: bottom-first sets, and the barcodes of both directions."""
    G, names = res["G"], res["names"]
    deg = pd.Series(dict(G.degree()))
    pos = nx.kamada_kawai_layout(G)
    ks = [1, 2, 3, 4, 5]
    fig = plt.figure(figsize=(20, 14))
    gs = fig.add_gridspec(2, 5, height_ratios=[1, 1.15], hspace=0.25)
    cols = ["#f47230", "#8a5cd1", "#1baf7a", "#257de0", "#c2185b", "#6d4c41", "#00838f"]
    for i, k in enumerate(ks):
        ax = fig.add_subplot(gs[0, i])
        keep = [v for v in G if deg[v] <= k]
        H = G.subgraph(keep)
        comps = sorted(nx.connected_components(H), key=lambda cc: (-len(cc), min(cc)))
        col = {v: cols[j % len(cols)] for j, cc in enumerate(comps) for v in cc}
        nx.draw_networkx_edges(G, pos, ax=ax, edge_color="#e3e3e3", width=0.8)
        nx.draw_networkx_edges(H, pos, ax=ax, edge_color="#444444", width=1.5)
        rest = [v for v in G if v not in col]
        nx.draw_networkx_nodes(G, pos, nodelist=rest, ax=ax, node_size=90, node_color="white",
                               edgecolors="#c4c4c4", linewidths=0.8)
        nx.draw_networkx_nodes(G, pos, nodelist=list(col), ax=ax, node_size=520,
                               node_color=[col[v] for v in col], edgecolors="white", linewidths=1)
        nx.draw_networkx_labels(G, pos, labels={v: names[v] for v in col}, ax=ax, font_size=7.5,
                                font_color="white")
        b1 = H.number_of_edges() - H.number_of_nodes() + len(comps)
        ax.set_title(("(a) " if i == 0 else "") + f"degree ≤ {k}\nβ₀ = {len(comps)}, β₁ = {b1}", fontsize=10, loc="left")
        ax.set_axis_off()
        ax.margins(0.1)

    # (b) barcode and (c) persistence diagram of the bottom-first filtration, drawn like Figure 4d,e
    f = {v: deg[v] for v in G}
    iv, bars = diagram(G, f)
    cycles = bottom_first_cycles(G, deg, names)
    sub = gs[1, :].subgridspec(1, 2, width_ratios=[1.6, 1], wspace=0.2)
    ax = fig.add_subplot(sub[0, 0])
    y, end = 0, 5.7
    for v, b, d, jn in sorted(bars, key=lambda x: (x[1], -(x[2] if np.isfinite(x[2]) else 99), names[x[0]])):
        b, d = int(b), d
        dd = end if not np.isfinite(d) else d
        ax.plot([b, dd], [y, y], color=H0C, lw=4, solid_capstyle="round")
        if not np.isfinite(d):
            ax.annotate("", xy=(5.9, y), xytext=(5.65, y), arrowprops=dict(arrowstyle="->", color=H0C, lw=1.6))
            txt = f"H₀: born at {names[v]} (k = {b}), never dies"
        else:
            txt = f"H₀: born at {names[v]} (k = {b}), dies at k = {int(d)} ({names[jn]} enters); lifetime {int(d) - b}"
        if b >= 3:
            ax.text(dd, y - 0.3, txt, fontsize=9, color=INK_2, ha="right")
        else:
            ax.text(b, y - 0.3, txt, fontsize=9, color=INK_2)
        y += 1.2
    for k, cyc in cycles:
        ax.plot([k, end], [y, y], color=H1C, lw=2)
        ax.annotate("", xy=(5.9, y), xytext=(5.65, y), arrowprops=dict(arrowstyle="->", color=H1C, lw=1.2))
        ax.text(k - 0.05, y - 0.3, f"H₁: cycle {'–'.join(cyc)} born at k = {k}", fontsize=8.5, color=INK_2,
                ha="right" if k >= 4 else "left")
        y += 0.95
    ax.set_xlim(0.6, 6.1)
    ax.set_ylim(y, -1.0)
    ax.set_yticks([])
    ax.set_xticks([1, 2, 3, 4, 5])
    ax.set_xlabel("threshold k (degree ≤ k), increasing →")
    ax.set_title("(b) Bottom-first barcode", loc="left", fontsize=11)
    cct.style(ax)

    ax = fig.add_subplot(sub[0, 1])
    ax.plot([0, 5.5], [0, 5.5], color="#cccccc", lw=1)
    inf_y = 6.2
    ax.axhline(inf_y, color="#cccccc", lw=1, ls="--")
    ax.text(0.55, inf_y + 0.15, "never dies (essential)", ha="left", va="bottom", fontsize=9, color=INK_2)
    pts = {}
    for v, b, d, jn in bars:
        dd = inf_y if not np.isfinite(d) else d
        pts.setdefault((b, dd), []).append(names[v])
    for (b, dd), labs in pts.items():
        ax.scatter([b], [dd], s=110, color=H0C, zorder=3, edgecolors="white")
        ax.text(b + 0.15, dd - 0.05, ", ".join(sorted(labs)), fontsize=10, color=H0C, ha="left", va="top")
    births = [k for k, _ in cycles]
    for k in sorted(set(births)):
        c = births.count(k)
        ax.scatter([k], [inf_y], s=70 + 30 * c, color=H1C, marker="s", zorder=3, edgecolors="white")
        ax.text(k, inf_y - 0.25, str(c), fontsize=9, color=H1C, ha="center", va="top")
    ax.set_xlim(0.5, 5.5)
    ax.set_ylim(0.5, 7.0)
    ax.set_yticks([1, 2, 3, 4, 5])
    ax.set_xticks([1, 2, 3, 4, 5])
    ax.set_xlabel("birth (k)")
    ax.set_ylabel("death (k)", labelpad=10)
    ax.scatter([], [], color=H0C, label="H₀ (component)")
    ax.scatter([], [], color=H1C, marker="s", label="H₁ (cycles; count)")
    ax.legend(frameon=False, loc="lower right")
    ax.set_title("(c) Bottom-first persistence diagram", loc="left", fontsize=11)
    cct.style(ax)
    fig.suptitle("Top-first versus bottom-first filtration of degree on the toy graph", x=0.01, ha="left",
                 fontsize=14, y=1.0)
    fig.savefig(path, dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def plot_summary(results, path):
    fig, axes = plt.subplots(len(results), 3, figsize=(20, 4.2 * len(results) + 3), squeeze=False, sharex=True,
                             gridspec_kw=dict(hspace=0.25, wspace=0.3))
    SHORT = {"Florentine families": "Florence", "Les Misérables": "Les Mis."}
    x = np.arange(len(M))
    for r, res in enumerate(results):
        T = res["table"]
        ax = axes[r, 0]
        ax.bar(x - 0.19, T["top_h0"], 0.36, color=TOPC, label="top-first", zorder=2)
        ax.bar(x + 0.19, T["bot_h0"], 0.36, color=BOTC, label="bottom-first", zorder=2)
        ax.set_ylabel(SHORT.get(res["title"], res["title"]), fontsize=11, color=INK)
        ax = axes[r, 1]
        ax.bar(x - 0.19, T["d0"], 0.36, color=H0C, label="H₀", zorder=2)
        ax.bar(x + 0.19, T["d1"], 0.36, color=H1C, label="H₁", zorder=2)
        ax.set_ylim(0, 1)
        ax = axes[r, 2]
        ax.bar(x - 0.19, T["top_h1_birth"], 0.36, color=TOPC, label="top-first", zorder=2)
        ax.bar(x + 0.19, T["bot_h1_birth"], 0.36, color=BOTC, label="bottom-first", zorder=2)
        ax.set_ylim(0, 1)
        for ax in axes[r]:
            ax.set_xticks(x)
            ax.set_xticklabels([LABELS[m] for m in M], rotation=55, ha="right", fontsize=8)
            cct.style(ax)
        if r == 0:
            for c, t in enumerate(("(a) H₀ bars", "(b) Bottleneck, top vs bottom", "(c) Median H₁ birth")):
                axes[r, c].set_title(t, loc="left", fontsize=10, pad=48)
                axes[r, c].legend(frameon=False, fontsize=8, ncol=2, loc="lower left", bbox_to_anchor=(-0.02, 0.98),
                                  handlelength=1, columnspacing=0.8)
    fig.suptitle("Top-first versus bottom-first filtrations of the nine measures (rank axis)",
                 x=0.01, ha="left", fontsize=14, y=1.0)
    fig.savefig(path, dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def networks():
    G = toy_graph()
    nets = [(G, dict(enumerate(NAMES)), "Toy graph")]
    K = unweighted_karate_graph()
    nets.append((K, {v: v for v in K}, "Karate club"))
    for key in ("florentine", "lesmis"):
        H, nm = ncd.load(key)
        nets.append((H, dict(enumerate(nm)), ncd.TITLES[key]))
    return nets


if __name__ == "__main__":
    out = Path("figures")
    out.mkdir(exist_ok=True)
    results = []
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 60)
    for G, names, title in networks():
        alpha = 0.6726 / float(np.max(np.linalg.eigvalsh(nx.to_numpy_array(G))))
        res = analyze(G, names, title, alpha)
        results.append(res)
        print(f"\n######## {title}")
        print(res["table"].round(3).to_string())
        print(f"mean pairwise rank distance  top-first H0 {res['mean_top_0']:.3f} H1 {res['mean_top_1']:.3f}"
              f" | bottom-first H0 {res['mean_bot_0']:.3f} H1 {res['mean_bot_1']:.3f}")
    plot_toy(results[0], out / "toy_direction.png")
    plot_summary(results, out / "direction_summary.png")
    print("\nSaved figures to", out.resolve())
