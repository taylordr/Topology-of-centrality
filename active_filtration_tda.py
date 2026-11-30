"""Active filtrations on the 12-node toy graph.

In an *active* filtration the filtration function is recomputed on the part of
the graph that is still present. Two constructions are compared with the
static superlevel filtrations of ``toy_compare_tda.py``:

* threshold (fixed-point) version, for a rule F(v, S) that depends on the
  induced subgraph G[S]: at threshold t, repeatedly delete every node with
  F(v, S) < t until nothing changes. For degree this is the k-core. When F is
  monotone (S subset S' implies F(v, S) <= F(v, S')) these sets are nested and
  equal the superlevel sets of an induced static function f* (the generalized
  core number), computed by peeling with a ratchet;
* peeling version, for any rule: repeatedly delete the node(s) with the lowest
  score recomputed on G[S]. The deletion order defines a nested filtration
  (nodes deleted last enter first).

Produces in ``figures/``:

* ``active_degree_kcore.png``   - the active degree filtration, round by round (toy)
* ``[<net>_]active_vs_static.png``      - peeling order, static-vs-active distances,
                                          active-vs-active H1 distances
* ``[<net>_]active_barcodes_betti.png`` - H0 and H1 barcodes and beta_1 curves of the
                                          active (peeling) filtrations
* ``fstar_barcodes.png``  - H0 and H1 barcodes of the generalized core number f*
                            (threshold version) of the four monotone measures, all networks

The peeling order and f* agree on which nodes are deleted first, but f* is
constant on each generalized core (for degree it is the core number), while
the peeling order splits a core by deletion round.

Usage: ``python active_filtration_tda.py [toy] [karate] [florentine] [lesmis]``
(default: all four).
"""

from pathlib import Path

import gudhi
import figstyle  # noqa: F401  (2x fonts, no suptitles)
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

import compare_centralities_tda as cct
from karate_centrality import compute_karate_centralities
from plot_centrality import CMAP, INK, INK_2, LABELS
from toy_compare_tda import NAMES, toy_graph

M = list(LABELS)
BLUE, ORANGE, GHOST = "#257de0", "#f47230", "#e3e3e3"
POS = {'a': (0, 1.0), 'b': (-0.9, 0.35), 'c': (-0.1, 0.0), 'd': (0.75, 0.45), 'e': (-0.95, 1.25),
       'f': (1.55, 1.05), 'g': (2.25, 0.45), 'h': (1.55, -0.15), 'i': (3.15, 0.45),
       'j': (3.75, 1.15), 'k': (3.95, 0.45), 'l': (3.75, -0.25)}


def scores(H, m, alpha):
    """Measure m recomputed on the (possibly disconnected) graph H.

    Degree, k-shell, Katz (fixed alpha) and subgraph centrality are left
    unnormalized, so they count walks or neighbors inside H and can only drop
    when nodes are deleted."""
    nodes = list(H)
    if m == "degree":
        return dict(H.degree())
    if m == "kshell":
        return nx.core_number(H)
    if m == "betweenness":
        return nx.betweenness_centrality(H, normalized=False)
    if m == "closeness":
        return nx.closeness_centrality(H)
    if m == "pagerank":
        return nx.pagerank(H, alpha=0.85)
    A = nx.to_numpy_array(H, nodelist=nodes)
    if m == "eigenvector":
        _, V = np.linalg.eigh(A)
        return dict(zip(nodes, np.abs(V[:, -1])))
    if m == "katz":
        return dict(zip(nodes, np.linalg.solve(np.eye(len(nodes)) - alpha * A, np.ones(len(nodes)))))
    if m == "subgraph":
        w, V = np.linalg.eigh(A)
        return dict(zip(nodes, (V ** 2) @ np.exp(w)))
    if m == "current_flow_betweenness":
        out = {v: 0.0 for v in H}
        for comp in nx.connected_components(H):
            C = H.subgraph(comp)
            if len(C) > 2:
                out.update(nx.current_flow_betweenness_centrality(C, normalized=False))
        return out
    raise ValueError(m)


def peel(G, m, alpha):
    """Delete the lowest-scoring node(s) of G[S], recomputing scores each round.

    Returns the round in which each node is deleted, the ratchet value (running
    maximum of the minimum score; the generalized core number when the rule is
    monotone) and the number of times a surviving node's score increased."""
    S, step, run, prev, increases = set(G), 0, -np.inf, None, 0
    rnd, ratchet = {}, {}
    while S:
        sc = scores(G.subgraph(S).copy(), m, alpha)
        if prev is not None:
            increases += sum(sc[v] > prev[v] + 1e-9 for v in S)
        low = min(sc[v] for v in S)
        out = [v for v in S if np.isclose(sc[v], low)]
        run = max(run, low)
        for v in out:
            rnd[v], ratchet[v] = step, run
        prev, S, step = sc, S - set(out), step + 1
    return pd.Series(rnd), pd.Series(ratchet), increases


def threshold_rounds(G, k):
    """Active degree filtration at threshold k: the sets after each deletion round."""
    S = {v for v in G if G.degree(v) >= k}
    rounds = [set(S)]
    while True:
        H = G.subgraph(S)
        drop = {v for v in S if H.degree(v) < k}
        if not drop:
            return rounds
        S -= drop
        rounds.append(set(S))


def plot_active_degree(G, path):
    ks = [4, 3, 2]
    R = {k: threshold_rounds(G, k) for k in ks}
    ncol = max(len(r) for r in R.values())
    fig, axes = plt.subplots(len(ks), ncol, figsize=(5.6 * ncol, 3.5 * len(ks)))
    for i, k in enumerate(ks):
        for j in range(ncol):
            ax = axes[i, j]
            ax.axis("off")
            if j >= len(R[k]):
                continue
            S = R[k][j]
            nxt = R[k][j + 1] if j + 1 < len(R[k]) else S
            H = G.subgraph(S)
            for u, v in G.edges():
                on = u in S and v in S
                pu, pv = POS[NAMES[u]], POS[NAMES[v]]
                ax.plot([pu[0], pv[0]], [pu[1], pv[1]], color="#7a7a7a" if on else GHOST,
                        lw=1.6 if on else 1, zorder=1)
            for v in G:
                p = POS[NAMES[v]]
                on = v in S
                col = (ORANGE if v not in nxt else BLUE) if on else "white"
                ax.scatter(*p, s=420, color=col, edgecolors=col if on else "#c8c8c8", lw=1.5, zorder=2)
                ax.text(*p, str(H.degree(v)) if on else str(G.degree(v)), ha="center", va="center",
                        fontsize=10, fontweight="bold", color="white" if on else "#b0b0b0", zorder=3)
                ax.text(p[0] + 0.2, p[1] + 0.24, NAMES[v], fontsize=8.5, color=INK_2, style="italic")
            ax.set_xlim(-1.4, 4.3)
            ax.set_ylim(-0.75, 1.65)
            ax.set_aspect("equal")
            last = j == len(R[k]) - 1
            if j == 0:
                ttl = f"k = {k}: start from degree ≥ {k}"
            elif last:
                ttl = f"round {j}: fixed point = {k}-core" + (" (empty)" if not S else "")
            else:
                ttl = f"round {j}"
            ax.set_title(ttl, loc="left", fontsize=12)
    fig.suptitle("Active degree filtration: degrees are recomputed inside the surviving set "
                 "(number = current degree; orange = deleted in the next round)",
                 x=0.02, ha="left", fontsize=14, y=1.0)
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def plot_active_vs_static(G, act, dist, Bact, mono, path, names=NAMES, title=None, distf=None):
    fig = plt.figure(figsize=(20, 20))
    gs = fig.add_gridspec(2, 2, height_ratios=[0.85, 1.1], width_ratios=[1, 1], hspace=0.62, wspace=0.42)

    ax = fig.add_subplot(gs[0, :])
    n = G.number_of_nodes()
    order = sorted(G, key=lambda v: (-G.degree(v), str(names[v])))
    data = act.loc[order, M].T
    norm = data.div(data.max(axis=1), axis=0)
    ax.imshow(norm.values, cmap=CMAP, aspect="auto", vmin=0, vmax=1)
    if n <= 20:
        for r, m in enumerate(M):
            for c, v in enumerate(order):
                val = int(data.loc[m, v]) + 1
                ax.text(c, r, str(val), ha="center", va="center", fontsize=8.5,
                        color="white" if norm.iloc[r, c] > 0.55 else INK)
    ax.set_xticks([x - 0.5 for x in range(1, len(order))], minor=True)
    ax.set_yticks([y - 0.5 for y in range(1, len(M))], minor=True)
    ax.grid(which="minor", color="white", linewidth=2 if n <= 40 else 0.6)
    ax.tick_params(which="both", length=0, colors=INK_2)
    ax.set_xticks(range(len(order)), [str(names[v]) for v in order],
                  fontsize=11 if n <= 20 else (7 if n <= 40 else 5.5),
                  rotation=0 if max(len(str(names[v])) for v in order) <= 2 else 90,
                  style="italic" if n <= 20 else "normal")
    ax.set_yticks(range(len(M)), [f"{LABELS[m]}" + (" (monotone)" if mono[m] else "") for m in M],
                  fontsize=10)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title("(a) Peeling order (darker = deleted later" + ("; number = round)" if n <= 20 else ")"),
                 loc="left", fontsize=12)

    ax = fig.add_subplot(gs[1, 0])
    x = np.arange(len(M))
    w = 0.2
    ax.bar(x - 1.5 * w, [dist[(m, 0)] for m in M], w, color=BLUE, label="H₀, peeling order")
    ax.bar(x - 0.5 * w, [dist[(m, 1)] for m in M], w, color="#7a7a7a", label="H₁, peeling order")
    if distf is not None:
        xm = [i for i, m in enumerate(M) if mono[m]]
        ax.bar(np.array(xm) + 0.5 * w, [distf[(M[i], 0)] for i in xm], w, color="white", edgecolor=BLUE,
               hatch="////", lw=1.2, label="H₀, f* (monotone only)")
        ax.bar(np.array(xm) + 1.5 * w, [distf[(M[i], 1)] for i in xm], w, color="white", edgecolor="#7a7a7a",
               hatch="////", lw=1.2, label="H₁, f* (monotone only)")
    ax.set_xticks(x, [LABELS[m] for m in M], rotation=55, ha="right")
    ax.set_ylabel("bottleneck distance (rank)")
    ax.legend(frameon=False, labelcolor=INK_2, fontsize=8.5, ncol=2, loc="lower left", bbox_to_anchor=(-0.02, 1.0),
              handlelength=1.2, columnspacing=0.8)
    cct.style(ax)
    ax.set_title("(b) Static vs active, same measure", loc="left", fontsize=12, pad=70 if distf is not None else 40)

    ax = fig.add_subplot(gs[1, 1])
    vmax = max(Bact.max(), 1e-9)
    ax.imshow(Bact, cmap=CMAP, vmin=0, vmax=vmax)
    for i in range(len(M)):
        for j in range(len(M)):
            if i != j:
                ax.text(j, i, f"{Bact[i, j]:.2f}".lstrip("0"), ha="center", va="center", fontsize=7.5,
                        color="white" if Bact[i, j] > 0.55 * vmax else INK)
    ax.set_xticks(range(len(M)), [LABELS[m] for m in M], rotation=55, ha="right", fontsize=9)
    ax.set_yticks(range(len(M)), [LABELS[m] for m in M], fontsize=9)
    ax.set_xticks(np.arange(-.5, len(M)), minor=True)
    ax.set_yticks(np.arange(-.5, len(M)), minor=True)
    ax.grid(which="minor", color="white", lw=2)
    ax.tick_params(which="both", length=0, colors=INK_2)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title("(c) H₁ distance between active filtrations", loc="left", fontsize=12, pad=70 if distf is not None else 40)
    fig.savefig(path, dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def plot_fstar_barcodes(results, path, key="fstar", xlabel="f* / max f* (decreasing →)",
                        suptitle="Generalized core numbers f* of the monotone measures: H₀ (blue) and H₁ (gray) barcodes",
                        show_levels=True):
    """H0 and H1 barcodes of value-normalized filtrations (default f*), networks x measures."""
    MONO = list(results[0][key].columns)
    fig, axes = plt.subplots(len(results), len(MONO), figsize=(4.9 * len(MONO), 4.6 * len(results)),
                             squeeze=False, gridspec_kw=dict(hspace=0.55, wspace=0.12))
    for r, res in enumerate(results):
        for c, m in enumerate(MONO):
            ax = axes[r, c]
            rf, names, f = res["rf"][m], res["names"], res[key][m]
            h0 = sorted(rf["bars"], key=lambda b: -(b[1] - (b[2] if np.isfinite(b[2]) else -0.02)))
            y = 0
            for u, b, d in h0:
                end = -0.02 if not np.isfinite(d) else d
                ax.plot([b, end], [y, y], color=BLUE, lw=2.6, solid_capstyle="round")
                if not np.isfinite(d):
                    ax.annotate("", xy=(-0.06, y), xytext=(-0.02, y), arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.3))
                y += 0.32
            h1 = np.sort(-rf["value"][1][:, 0])[::-1]
            ys = y + 0.25 + np.linspace(0, 1.2, len(h1)) if len(h1) > 1 else np.array([y + 0.25])
            if len(h1) <= 300:
                for yy, bb in zip(ys, h1):
                    ax.plot([bb, -0.02], [yy, yy], color="#7a7a7a", lw=0.7)
            else:
                ax.fill_betweenx(ys, h1, -0.02, color="#7a7a7a", lw=0)
            ax.set_ylim(ys[-1] + 0.3, -0.4)
            ax.set_xlim(1.05, -0.08)
            ax.set_yticks([])
            cct.style(ax)
            levels = int(f.nunique())
            ax.set_title(f"{LABELS[m]}\n{len(h0)} H₀, {len(h1)} H₁" + (f"; {levels} levels" if show_levels else ""),
                         loc="left", fontsize=10)
            if c == 0:
                ax.set_ylabel({"Florentine families": "Florence", "Les Misérables": "Les Mis."}.get(res["title"], res["title"]), fontsize=11, color=INK)
            if r == len(results) - 1:
                ax.set_xlabel(xlabel, fontsize=9)
            ax.set_xticks([1, 0.5, 0])
    fig.suptitle(suptitle, x=0.02, ha="left", fontsize=14, y=1.0)
    fig.savefig(path, dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def analyze(G, names, label, title, out, plot_degree=False):
    """Static vs active (peeling) filtrations of the nine measures on G."""
    alpha = 0.6726 / float(np.max(np.linalg.eigvalsh(nx.to_numpy_array(G))))
    static = compute_karate_centralities(G, katz_alpha=alpha)[M]
    peeled = {m: peel(G, m, alpha) for m in M}
    act = pd.DataFrame({m: peeled[m][0] for m in M}).sort_index().astype(float)
    increases = {m: int(peeled[m][2]) for m in M}
    mono = {m: m in ("degree", "kshell", "katz", "subgraph") for m in M}   # walk / neighbor counts
    print(f"\n######## {label}: n = {G.number_of_nodes()}, m = {G.number_of_edges()}")
    print("score increases observed while peeling:", increases)
    for m in M:
        last = act[m] == act[m].max()
        print(f"{m:26s} rounds {int(act[m].max()) + 1:3d}  last survivors {[names[v] for v in act.index[last]]}"
              f"  first deleted {[names[v] for v in act.index[act[m] == 0]][:8]}")
    core = pd.Series(nx.core_number(G))
    for m in ("katz", "subgraph"):
        f = peeled[m][1]
        same = all((f[u] > f[v]) == (core[u] > core[v]) for u in G for v in G)
        print(f"generalized cores of {m} {'coincide' if same else 'do not coincide'} with the k-cores")

    MONO = [m for m in M if mono[m]]
    fstar = pd.DataFrame({m: peeled[m][1] for m in MONO}).sort_index().astype(float)
    rs, ra = cct.diagrams(G, static), cct.diagrams(G, act)
    rf = cct.diagrams(G, fstar)
    distf = {(m, d): gudhi.bottleneck_distance(rs[m]["rank"][d], rf[m]["rank"][d]) for m in MONO for d in (0, 1)}
    distfp = {(m, d): gudhi.bottleneck_distance(rf[m]["rank"][d], ra[m]["rank"][d]) for m in MONO for d in (0, 1)}
    print("f* levels:", {m: int(fstar[m].nunique()) for m in MONO},
          " peeling rounds:", {m: int(act[m].max()) + 1 for m in MONO})
    print("static vs f* (rank) H0/H1:", {m: (round(distf[(m, 0)], 3), round(distf[(m, 1)], 3)) for m in MONO})
    print("f* vs peeling (rank) H0/H1:", {m: (round(distfp[(m, 0)], 3), round(distfp[(m, 1)], 3)) for m in MONO})
    print("f* H0 bars:", {m: len(rf[m]["bars"]) for m in MONO},
          " f*(degree) equals core number:", bool((fstar["degree"].sort_index() == pd.Series(nx.core_number(G)).sort_index()).all()))
    fst = {}
    for d in (0, 1):
        Bf = np.array([[gudhi.bottleneck_distance(rf[a]["rank"][d], rf[b]["rank"][d]) for b in MONO] for a in MONO])
        fst[d] = Bf
        print(f"f* pairwise rank H{d} among {MONO}:\n", np.array2string(Bf, precision=3))
    dist = {(m, d): gudhi.bottleneck_distance(rs[m]["rank"][d], ra[m]["rank"][d]) for m in M for d in (0, 1)}
    print("static vs active (rank) H0:", {m: round(dist[(m, 0)], 3) for m in M})
    print("static vs active (rank) H1:", {m: round(dist[(m, 1)], 3) for m in M})
    iu = np.triu_indices(len(M), 1)
    Bact, summary = {}, {}
    for d in (0, 1):
        Bs = np.array([[gudhi.bottleneck_distance(rs[a]["rank"][d], rs[b]["rank"][d]) for b in M] for a in M])
        Ba = np.array([[gudhi.bottleneck_distance(ra[a]["rank"][d], ra[b]["rank"][d]) for b in M] for a in M])
        Ba[Ba < 1e-12] = 0.0
        Bact[d] = Ba
        summary[d] = (Bs[iu].mean(), Ba[iu].mean())
        print(f"H{d}: mean pairwise distance static {Bs[iu].mean():.3f}, active {Ba[iu].mean():.3f}")
        print(np.array2string(Ba, precision=3))
    for m in M:
        print(f"{m:26s} static H0 bars {len(rs[m]['bars'])}, active H0 bars {len(ra[m]['bars'])} "
              f"{[(names[u], round(b, 2), round(dd, 2)) for u, b, dd in ra[m]['bars']][:4]}")
    rho = pd.Series({m: static[m].corr(act[m], method="spearman") for m in M})
    print("Spearman static vs active:", rho.round(2).to_dict())

    if plot_degree:
        plot_active_degree(G, out / "active_degree_kcore.png")
    prefix = "" if label == "toy" else f"{label}_"
    plot_active_vs_static(G, act, dist, Bact[1], mono, out / f"{prefix}active_vs_static.png",
                          names=names, title=None if label == "toy" else title, distf=distf)

    def top_set(m):
        top = [str(names[v]) for v in act.index[act[m] == act[m].max()]]
        if len(top) > 4:
            return f"{len(top)} tied nodes"
        return ("node " if len(top) == 1 else "nodes ") + ", ".join(top)

    n = G.number_of_nodes()
    cyc = G.number_of_edges() - n + 1
    step = max(1, int(np.ceil(cyc / 3)))
    cct.plot_barcodes_betti(ra, M, out / f"{prefix}active_barcodes_betti.png",
                            title=f"Active (peeling) filtrations of the nine measures: {title}",
                            nodename=lambda v: f"node {names[v]}", single=top_set,
                            ymax=cyc * 1.05 + 0.3, yticks=tuple(range(0, cyc + 1, step)),
                            xticks=(1,) + tuple(np.linspace(0, n, 4).astype(int)[1:]))
    return dict(title=title, G=G, names=names, fstar=fstar, rf=rf, dist=dist, distf=distf, distfp=distfp)


if __name__ == "__main__":
    import sys
    from karate_centrality import unweighted_karate_graph
    import network_compare_tda as ncd

    out = Path("figures")
    out.mkdir(exist_ok=True)
    nets = sys.argv[1:] or ["toy", "karate", "florentine", "lesmis"]
    results = []
    for net in nets:
        if net == "toy":
            results.append(analyze(toy_graph(), NAMES, "toy", "Toy graph", out, plot_degree=True))
        elif net == "karate":
            G = unweighted_karate_graph()
            results.append(analyze(G, {v: v for v in G}, "karate", "Karate club", out))
        else:
            G, names = ncd.load(net)
            results.append(analyze(G, names, net, ncd.TITLES[net], out))
    if len(results) > 1:
        plot_fstar_barcodes(results, out / "fstar_barcodes.png")
    print("\nSaved figures to", out.resolve())
