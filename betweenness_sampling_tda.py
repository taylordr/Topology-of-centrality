"""Sampled betweenness: speed-up versus fidelity of the persistence diagrams.

Betweenness is estimated from M sampled node pairs (s, t): one shortest s-t path
is drawn uniformly at random and its interior nodes are credited
(Riondato & Kornaropoulos, 2016). For six sample sizes M, an ensemble of R
estimates is computed; for each estimate we record the run time and the
bottleneck distance between its superlevel diagrams (H0, H1; rank and value
normalization) and those of exact betweenness (Brandes, 2001).

Writes ``figures/betweenness_sampling.png``.
Usage: ``python betweenness_sampling_tda.py [n_nodes]``.
"""
import sys
import time
from collections import deque
from pathlib import Path

import gudhi
import figstyle  # noqa: F401  (2x fonts, no suptitles)
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

from direction_tda import diagram, rank_filtration
import compare_centralities_tda as cct

H0C, H1C, INK2 = "#257de0", "#7a7a7a", "#666666"


def sampled_betweenness(G, M, rng):
    nodes = list(G)
    idx = {v: i for i, v in enumerate(nodes)}
    adj = [[idx[u] for u in G[v]] for v in nodes]
    n = len(nodes)
    bc = np.zeros(n)
    for _ in range(M):
        s, t = rng.choice(n, 2, replace=False)
        dist = {s: 0}
        sigma = {s: 1.0}
        preds = {s: []}
        q = deque([s])
        found = False
        while q:
            v = q.popleft()
            if found and dist[v] >= dist[t]:
                break
            for w in adj[v]:
                if w not in dist:
                    dist[w] = dist[v] + 1
                    sigma[w] = 0.0
                    preds[w] = []
                    q.append(w)
                    if w == t:
                        found = True
                if dist[w] == dist[v] + 1:
                    sigma[w] += sigma[v]
                    preds[w].append(v)
        if t not in dist:
            continue
        v = t
        while True:
            ps = preds[v]
            p = ps[rng.choice(len(ps), p=np.array([sigma[x] for x in ps]) / sigma[v])] if len(ps) > 1 else ps[0]
            if p == s:
                break
            bc[p] += 1.0 / M
            v = p
    return {v: bc[idx[v]] for v in nodes}


def diagrams(G, c):
    import pandas as pd
    c = pd.Series(c)
    out = {}
    out["rank"] = diagram(G, rank_filtration(G, c, top=True))[0]
    m = c.max() if c.max() > 0 else 1.0
    out["value"] = diagram(G, {v: -c[v] / m for v in G})[0]
    return out


def run(G, Ms, R=10, seed=0):
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    exact = nx.betweenness_centrality(G, normalized=True)
    t_exact = time.perf_counter() - t0
    D_ex = diagrams(G, exact)
    res = {}
    for M in Ms:
        times, d = [], {(k, dim): [] for k in ("rank", "value") for dim in (0, 1)}
        rho = []
        for r in range(R):
            t0 = time.perf_counter()
            est = sampled_betweenness(G, M, rng)
            times.append(time.perf_counter() - t0)
            D = diagrams(G, est)
            for k in ("rank", "value"):
                for dim in (0, 1):
                    d[(k, dim)].append(gudhi.bottleneck_distance(D[k][dim], D_ex[k][dim]))
            from scipy.stats import spearmanr
            rho.append(spearmanr([exact[v] for v in G], [est[v] for v in G]).statistic)
        res[M] = dict(time=np.array(times), d={k: np.array(v) for k, v in d.items()}, rho=np.array(rho))
        print(f"M={M:6d}  speed-up {t_exact / np.median(times):7.1f}x  "
              f"rank H0 {np.median(d[('rank', 0)]):.3f} H1 {np.median(d[('rank', 1)]):.3f}  "
              f"value H0 {np.median(d[('value', 0)]):.3f} H1 {np.median(d[('value', 1)]):.3f}  rho {np.median(rho):.3f}",
              flush=True)
    return t_exact, res, exact


def plot(G, label, t_exact, res, path, exact=None):
    Ms = sorted(res)
    fig, axes = plt.subplots(2, 2, figsize=(17, 15), gridspec_kw=dict(hspace=0.38, wspace=0.38))
    axes = axes.ravel()
    ax0, axes = axes[0], axes[1:]
    pos = {v: G.nodes[v]["pos"] for v in G}
    c = np.array([exact[v] for v in G])
    order = np.argsort(c)
    nodes = [list(G)[i] for i in order]
    import networkx as _nx
    _nx.draw_networkx_edges(G, pos, ax=ax0, edge_color="#dddddd", width=0.3)
    sc = ax0.scatter([pos[v][0] for v in nodes], [pos[v][1] for v in nodes], c=[exact[v] for v in nodes],
                     s=[4 + 600 * exact[v] / c.max() for v in nodes], cmap="Blues", vmin=-0.1 * c.max(), zorder=3)
    ax0.set_aspect("equal")
    ax0.set_axis_off()
    ax0.set_title("(a) Exact betweenness", loc="left")
    sp = [t_exact / res[M]["time"] for M in Ms]
    ax = axes[0]
    ax.plot(Ms, [np.median(s) for s in sp], "o-", color="#191919")
    ax.fill_between(Ms, [np.percentile(s, 10) for s in sp], [np.percentile(s, 90) for s in sp], color="#cccccc")
    ax.axhline(1, color=INK2, lw=0.8, ls="--")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("sampled node pairs M"); ax.set_ylabel("speed-up over exact")
    ax.set_title(f"(b) Speed-up (exact: {t_exact:.1f} s)", loc="left")
    for j, k in enumerate(("rank", "value")):
        ax = axes[1 + j]
        for dim, col in ((0, H0C), (1, H1C)):
            med = [np.median(res[M]["d"][(k, dim)]) for M in Ms]
            lo = [np.percentile(res[M]["d"][(k, dim)], 10) for M in Ms]
            hi = [np.percentile(res[M]["d"][(k, dim)], 90) for M in Ms]
            ax.plot(Ms, med, "o-", color=col, label=f"H{'₀₁'[dim]}")
            ax.fill_between(Ms, lo, hi, color=col, alpha=0.2)
        ax.set_xscale("log")
        ax.set_ylim(0, None)
        ax.set_xlabel("sampled node pairs M")
        ax.set_ylabel("distance to exact diagram")
        ax.set_title(f"({'cd'[j]}) {k.capitalize()} normalization", loc="left")
        ax.legend(frameon=False)
    for ax in axes:
        cct.style(ax)
    fig.suptitle(f"Sampled betweenness on {label}: median and 10–90% band over the ensemble",
                 x=0.01, ha="left", fontsize=13, y=1.02)
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 1500
    G = nx.random_geometric_graph(n, radius=np.sqrt(8 / (np.pi * n)), seed=1)
    G = nx.Graph(G.subgraph(max(nx.connected_components(G), key=len)))
    G = nx.convert_node_labels_to_integers(G, label_attribute="old")
    label = f"a random geometric graph (n = {G.number_of_nodes()}, m = {G.number_of_edges()})"
    print(label)
    Ms = [30, 100, 300, 1000, 2000, 4000]
    t_exact, res, exact = run(G, Ms, R=10)
    Path("figures").mkdir(exist_ok=True)
    import pickle
    pickle.dump((t_exact, res, exact), open("figures/betweenness_sampling.pkl", "wb"))
    plot(G, label, t_exact, res, Path("figures") / "betweenness_sampling.png", exact)
