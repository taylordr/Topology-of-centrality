"""Compare the nine centralities by persistent homology on three more networks.

Networks shipped with NetworkX, edge weights ignored:

* ``kite``       - Krackhardt's kite (10 nodes), built so that degree, betweenness
                   and closeness each pick a different top node;
* ``florentine`` - Padgett's Florentine families marriage network (15 families;
                   the isolated Pucci family is dropped so the graph is connected,
                   which current-flow betweenness requires);
* ``lesmis``     - character co-occurrence in Les Miserables (77 characters).

Katz centrality uses the same relative attenuation as the karate-club pilot,
alpha = 0.6726 / lambda_1 (alpha = 0.1 on the karate club), because alpha = 0.1
exceeds 1 / lambda_1 on Les Miserables.

For each network ``<net>`` this writes to ``figures/``:

* ``<net>_overview.png``   - the network (node size = degree) and the measures x
                             nodes heatmap, rows ordered by the first principal
                             component of node ranks
* ``<net>_barcodes_betti.png`` - H0 and H1 barcodes (value) and beta_1 vs top-k (rank)
* ``<net>_bottleneck.png``     - bottleneck distances, H0/H1 x value/rank

Usage::

    python network_compare_tda.py                      # the three built-in networks
    python network_compare_tda.py kite                 # one of them
    python network_compare_tda.py --file data/polblogs.gml --name polblogs \\
        --title "Political blogs"                      # a downloaded network
"""

import re
import sys
from pathlib import Path

import gudhi
import figstyle  # noqa: F401  (2x fonts, no suptitles)
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

import compare_centralities_tda as cct
from karate_centrality import compute_karate_centralities
from plot_centrality import CMAP, INK, INK_2, LABELS, rank_pca_order

TITLES = {"kite": "Krackhardt kite", "florentine": "Florentine families",
          "lesmis": "Les Misérables"}
KITE = ["Andre", "Beverly", "Carol", "Diane", "Ed", "Fernando", "Garth", "Heather", "Ike", "Jane"]


def load(net, path=None):
    """Return an integer-labelled connected simple graph and the node names.

    ``path`` loads a downloaded network instead of a built-in one: GML (.gml),
    GraphML (.graphml) or a whitespace-separated edge list (anything else).
    Direction, multi-edges, self-loops and weights are dropped and the largest
    connected component is kept.
    """
    if path is not None:
        path = Path(path)
        if path.suffix == ".gml":
            text = path.read_text(errors="replace")
            if "multigraph" not in text:          # e.g. polblogs.gml has repeated edges
                text = re.sub(r"\bgraph\s*\[", "graph [\n  multigraph 1", text, count=1)
            try:
                G0 = nx.parse_gml(text, label="label")
            except Exception:
                G0 = nx.parse_gml(text, label="id")
        elif path.suffix == ".graphml":
            G0 = nx.read_graphml(path)
        else:
            G0 = nx.read_edgelist(path, comments="%", data=False)
        G = nx.Graph()
        G.add_edges_from((u, v) for u, v in G0.edges() if u != v)
    elif net == "kite":
        G = nx.relabel_nodes(nx.krackhardt_kite_graph(), dict(enumerate(KITE)))
    elif net == "florentine":
        G = nx.florentine_families_graph()
    else:
        G = nx.les_miserables_graph()
    G = nx.Graph(G.edges())                                      # drop weights
    if not nx.is_connected(G):
        G = G.subgraph(max(nx.connected_components(G), key=len)).copy()
    names = sorted(G, key=str)
    H = nx.relabel_nodes(G, {u: i for i, u in enumerate(names)})  # gudhi needs integers
    return H, names


def lambda1(G):
    return float(np.max(np.linalg.eigvalsh(nx.to_numpy_array(G))))


def plot_overview(G, names, df, path, title):
    n = G.number_of_nodes()
    measures, scores, explained = rank_pca_order(df)
    deg = df["degree"]
    order = sorted(df.index, key=lambda v: (-deg[v], names[v]))
    raw = df.loc[order, measures].T
    data = raw.sub(raw.min(axis=1), axis=0).div(raw.max(axis=1) - raw.min(axis=1), axis=0)

    big = n > 25
    fig = plt.figure(figsize=(19, 17 if not big else 19))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.1, 0.9 if not big else 1.0], hspace=0.2 if not big else 0.12)
    ax = fig.add_subplot(gs[0])
    pos = nx.kamada_kawai_layout(G) if n <= 300 else nx.spring_layout(G, seed=1, iterations=200)
    nx.draw_networkx_edges(G, pos, ax=ax, edge_color="#c8c8c8", width=0.8)
    nx.draw_networkx_nodes(G, pos, ax=ax, node_color="#338ced", edgecolors="white",
                           node_size=[80 + (1100 if not big else 600) * deg[v] / deg.max() for v in G])
    show = G.nodes if not big else df["degree"].nlargest(6).index
    nx.draw_networkx_labels(G, {v: (x, y + (0.075 if not big else 0.05)) for v, (x, y) in pos.items()},
                            labels={v: names[v] for v in show}, ax=ax,
                            font_size=8.5 if not big else 8, font_color=INK)
    ax.set_title(f"(a) {title}", loc="left", fontsize=12)
    ax.axis("off")
    ax.set_aspect("equal")

    ax = fig.add_subplot(gs[1])
    im = ax.imshow(data.values, cmap=CMAP, aspect="auto", vmin=0, vmax=1)
    ax.set_xticks([x - 0.5 for x in range(1, len(order))], minor=True)
    ax.set_yticks([y - 0.5 for y in range(1, len(measures))], minor=True)
    ax.grid(which="minor", color="white", linewidth=(2 if not big else 0.8) if n <= 100 else 0)
    ax.tick_params(which="minor", length=0)
    ax.set_yticks(range(len(measures)), [f"{LABELS[m]} ({scores[m]:+.2f})" for m in measures],
                  fontsize=10)
    if n <= 100:
        ax.set_xticks(range(len(order)), [names[v] for v in order], rotation=90,
                      fontsize=9 if not big else 6.5)
    else:
        ax.set_xticks([])
        ax.set_xlabel(f"{n} nodes, sorted by degree", color=INK_2)
    ax.tick_params(length=0, colors=INK_2)
    for sp in ax.spines.values():
        sp.set_visible(False)
    if not big:
        for r, m in enumerate(measures):
            rk = raw.loc[m].rank(ascending=False, method="min").astype(int)
            for c, v in enumerate(order):
                ax.text(c, r, str(rk[v]), ha="center", va="center", fontsize=8.5,
                        color="white" if data.iloc[r, c] > 0.55 else INK)
    cb = fig.colorbar(im, ax=ax, orientation="vertical", fraction=0.02, pad=0.01, ticks=[0, 1])
    cb.ax.set_yticklabels(["lowest", "highest"])
    cb.outline.set_visible(False)
    note = "number in cell = rank within the measure; " if not big else ""
    ax.set_title("(b) Centrality by node, scaled per measure", loc="left", fontsize=12)
    fig.savefig(path, dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def run(net, path=None):
    G, names = load(net, path)
    TITLES.setdefault(net, net)
    n, m_e = G.number_of_nodes(), G.number_of_edges()
    lam = lambda1(G)
    df = compute_karate_centralities(G, katz_alpha=0.6726 / lam)
    M = list(df.columns)
    res = cct.diagrams(G, df)

    print(f"\n######## {net}: n = {n}, m = {m_e}, cycles = {m_e - n + 1}, lambda1 = {lam:.3f}")
    rho = df.corr(method="spearman")
    iu = np.triu_indices(len(M), 1)
    print(f"Spearman range {np.nanmin(rho.values[iu]):.2f}-{np.nanmax(rho.values[iu]):.2f}")
    print(rho.round(2).to_string())
    for m in M:
        r = df[m].sort_values(ascending=False)
        print(f"{m:26s} top5 {[names[u] for u in r.index[:5]]}  H0 "
              f"{[(names[u], round(b, 3), round(d, 3)) for u, b, d in res[m]['bars']]}  "
              f"junctions {[names[u] if u is not None else None for u in res[m]['bar_junctions']]}  "
              f"beta1 {res[m]['beta1'].tolist() if n <= 20 else res[m]['beta1'][[4, 9, 14, 19, 29, 39]].tolist()}")
    B = {}
    for norm in ("value", "rank"):
        for dim in (0, 1):
            A = np.array([[gudhi.bottleneck_distance(res[a][norm][dim], res[b][norm][dim])
                           for b in M] for a in M])
            A[A < 1e-12] = 0.0
            B[(norm, dim)] = A
            print(f"\nBottleneck H{dim}, {norm}:\n", np.array2string(A, precision=3))
    S = 1 - rho.values
    from scipy.stats import pearsonr
    for k, A in B.items():
        ok = np.isfinite(S[iu])
        print("corr(bottleneck, 1-rho)", k, round(pearsonr(A[iu][ok], S[iu][ok])[0], 2))

    def top_set(m):
        c = df[m]
        top = [names[v] for v in c.index[np.isclose(c, c.max())]]
        if len(top) == 1:
            return f"node {top[0]}"
        return ("nodes " + ", ".join(top)) if len(top) <= 4 else f"{len(top)} tied nodes"

    out = Path("figures")
    out.mkdir(exist_ok=True)
    plot_overview(G, names, df, out / f"{net}_overview.png", TITLES[net])
    cyc = m_e - n + 1
    step = max(1, int(np.ceil(cyc / 3)))
    cct.plot_barcodes_betti(res, M, out / f"{net}_barcodes_betti.png",
                            title=f"Superlevel filtrations of nine centralities: {TITLES[net]}",
                            nodename=lambda u: f"node {names[u]}", single=top_set,
                            ymax=cyc * 1.05 + 0.3, yticks=tuple(range(0, cyc + 1, step)),
                            xticks=(1,) + tuple(np.linspace(0, n, 4).astype(int)[1:]))
    cct.plot_bottleneck(B, M, out / f"{net}_bottleneck.png",
                        title=f"{TITLES[net]}: bottleneck distance between persistence diagrams")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("nets", nargs="*", default=["kite", "florentine", "lesmis"],
                    help="built-in networks to run (kite, florentine, lesmis)")
    ap.add_argument("--file", help="a downloaded network file (.gml, .graphml or edge list)")
    ap.add_argument("--name", help="short name for the downloaded network, used in file names")
    ap.add_argument("--title", help="title for the downloaded network, used in figures")
    a = ap.parse_args()
    if a.file:
        name = a.name or Path(a.file).stem
        TITLES[name] = a.title or name
        run(name, a.file)
    else:
        for net in a.nets:
            run(net)
    print("\nSaved figures to", Path("figures").resolve())
