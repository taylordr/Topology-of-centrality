"""Multiparameter (bi)filtrations of the Katz and PageRank families.

Two constructions, each at the six parameter values of ``param_family_tda.py``:

1. Parameter-axis bifiltration X_{t,i} = {v : c_i(v) >= t}, i = 1..6 indexing alpha.
   This is a bifiltration only if X_{t,i} is contained in X_{t,i+1}. Katz and
   PageRank are both resolvent centralities w_alpha = (I - alpha M)^{-1} 1 with
   M >= 0 (M = A for Katz, M = A D^{-1} for PageRank; PageRank = (1-alpha)/n w_alpha),
   and w_alpha(v) is nondecreasing in alpha for every v. Max-normalization
   destroys the nesting; the *tight* rescaling
       g_1 = max w_1,   g_{i+1} = g_i * min_v w_{i+1}(v) / w_i(v),   c_i = w_i / g_i
   keeps it and aligns successive rows as closely as nesting allows. Among all
   nested rescalings it maximizes the rank of the H0 map (t, i) -> (t, i+1).
   Invariants: Hilbert functions beta_0, beta_1 on the grid of critical values,
   and the rank of H0 along alpha, rk((t,i) -> (t,i+1)).

2. Joint-threshold multifiltration of the vector (v_1, ..., v_6), v_i = c_i / max c_i
   (value-normalized, as in the rest of the paper): Y_s = {v : v_i(v) >= s_i for all i}.
   It is always a multifiltration. We show the bifiltration of the two extreme
   values (alpha_1, alpha_6), its matching distance between Katz and PageRank,
   and the diagonal ("consensus") filtration of min_i v_i.

Writes to ``figures/``:

* ``multiparam_axis_hilbert.png``     - beta_0 and beta_1 of construction 1, networks x family
* ``multiparam_joint_hilbert.png``    - beta_0 and beta_1 of the (alpha_1, alpha_6) bifiltration
* ``multiparam_consensus_barcodes.png`` - H0 and H1 barcodes of the consensus filtration
* ``multiparam_rival_steps.png``  - karate club: faction components at alpha_i and the nodes alpha_{i+1} adds
* ``multiparam_survival.png``     - fraction of multi-component thresholds whose rivals survive each step
* ``multiparam_normalization.png`` - monotone unnormalized scores vs non-nested normalized ones
* ``multiparam_consensus_networks.png`` - consensus score and its rival components (karate, Florence)

Usage: ``python multiparam_tda.py`` (toy, karate, florentine, lesmis). Edge weights are ignored.
"""

from pathlib import Path

import gudhi
import figstyle  # noqa: F401  (2x fonts, no suptitles)
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap

import active_filtration_tda as aft
import compare_centralities_tda as cct
import network_compare_tda as ncd
from karate_centrality import unweighted_karate_graph
from param_family_tda import KATZ_FRACS, PR_ALPHAS, lambda1
from plot_centrality import INK, INK_2
from toy_compare_tda import NAMES, toy_graph

FAMS = ("katz", "pagerank")
FAMLAB = {"katz": "Katz", "pagerank": "PageRank"}
PLAB = {"katz": [f"{f:.2f}" for f in KATZ_FRACS], "pagerank": [f"{a:g}" for a in PR_ALPHAS]}
PSYM = {"katz": "αλ₁", "pagerank": "α"}
RAMP = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]


def networks():
    out = [("toy", toy_graph(), dict(enumerate(NAMES)), "Toy graph"),
           ("karate", unweighted_karate_graph(), None, "Karate club")]
    for net in ("florentine", "lesmis"):
        G, names = ncd.load(net)
        out.append((net, G, dict(enumerate(names)), ncd.TITLES[net]))
    return [(k, G, nm or {v: v for v in G}, t) for k, G, nm, t in out]


def resolvent(G, fam):
    """n x 6 matrix of w_alpha = (I - alpha M)^{-1} 1, rows in sorted node order."""
    nodes = sorted(G)
    A = nx.to_numpy_array(G, nodelist=nodes, weight=None)
    n = len(nodes)
    if fam == "katz":
        M, alphas = A, [f / lambda1(G) for f in KATZ_FRACS]
    else:
        M, alphas = A / A.sum(axis=0, keepdims=True), PR_ALPHAS
    W = np.column_stack([np.linalg.solve(np.eye(n) - a * M, np.ones(n)) for a in alphas])
    return nodes, W


def tight(W):
    r = W[:, 1:] / W[:, :-1]
    g = np.r_[W[:, 0].max(), W[:, 0].max() * np.cumprod(r.min(axis=0))]
    return W / g, r.argmin(axis=0)


def betti(G, nodes, keep):
    H = G.subgraph([nodes[j] for j in np.flatnonzero(keep)])
    b0 = nx.number_connected_components(H) if len(H) else 0
    return b0, H.number_of_edges() - H.number_of_nodes() + b0


def h0_rank(G, nodes, a, b):
    """rank of H0(G[a]) -> H0(G[b]) for boolean masks a <= b."""
    H = G.subgraph([nodes[j] for j in np.flatnonzero(b)])
    lab = {}
    for k, cc in enumerate(nx.connected_components(H)):
        lab.update(dict.fromkeys(cc, k))
    return len({lab[nodes[j]] for j in np.flatnonzero(a)})


def axis_invariants(G, nodes, C):
    T = np.unique(C)[::-1]
    B0 = np.zeros((6, len(T)), int)
    B1 = np.zeros_like(B0)
    R = np.full((5, len(T)), -1)
    for i in range(6):
        for k, t in enumerate(T):
            B0[i, k], B1[i, k] = betti(G, nodes, C[:, i] >= t)
            if i < 5 and B0[i, k] >= 2:
                R[i, k] = h0_rank(G, nodes, C[:, i] >= t, C[:, i + 1] >= t)
    return T, B0, B1, R


def joint_invariants(G, nodes, V):
    S, T = np.unique(V[:, 0])[::-1], np.unique(V[:, 5])[::-1]
    B0 = np.zeros((len(T), len(S)), int)
    B1 = np.zeros_like(B0)
    for a, s in enumerate(S):
        for b, t in enumerate(T):
            B0[b, a], B1[b, a] = betti(G, nodes, (V[:, 0] >= s) & (V[:, 5] >= t))
    return S, T, B0, B1


def line_diagrams(G, nodes, V, p, d):
    """H0, H1 diagrams of the bifiltration (V[:,0], V[:,5]) restricted to the line
    u -> p - u d (thresholds decrease), as a sublevel filtration in u."""
    u = np.maximum((p[0] - V[:, 0]) / d[0], (p[1] - V[:, 5]) / d[1])
    idx = {v: j for j, v in enumerate(nodes)}
    st = gudhi.SimplexTree()
    for v in nodes:
        st.insert([idx[v]], u[idx[v]])
    for a, b in G.edges():
        st.insert([idx[a], idx[b]], max(u[idx[a]], u[idx[b]]))
    st.compute_persistence(persistence_dim_max=True)
    out = []
    for k in (0, 1):
        D = st.persistence_intervals_in_dimension(k)
        out.append(D if len(D) else np.empty((0, 2)))
    return out


def matching_distance(G, nodes, V1, V2, n_angles=9, n_offsets=21):
    """Approximate matching distance (sup over a grid of lines of weighted bottleneck)."""
    best = [0.0, 0.0]
    for th in np.linspace(0, np.pi / 2, n_angles + 2)[1:-1]:
        d = np.array([np.cos(th), np.sin(th)])
        d = d / d.max()
        w = d.min()
        for r in np.linspace(-1, 1, n_offsets):
            p = (1 + max(r, 0), 1 + max(-r, 0))
            D1, D2 = line_diagrams(G, nodes, V1, p, d), line_diagrams(G, nodes, V2, p, d)
            for k in (0, 1):
                best[k] = max(best[k], w * gudhi.bottleneck_distance(D1[k], D2[k]))
    return best


def _cmap(vmax):
    k = max(int(vmax), 1)
    if k > 8:                                   # many Betti values: continuous ramp
        from matplotlib.colors import Normalize
        return LinearSegmentedColormap.from_list("h", RAMP), Normalize(0, k)
    cols = RAMP if k + 1 >= len(RAMP) else RAMP[:k + 1]
    cmap = LinearSegmentedColormap.from_list("h", cols, N=k + 1)
    return cmap, BoundaryNorm(np.arange(-0.5, k + 1.5), cmap.N)


def _colorbar(fig, ax, im, vmax):
    ticks = np.unique(np.linspace(0, vmax, min(vmax, 4) + 1).round().astype(int))
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.02, ticks=ticks)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=7, colors=INK_2, length=0)


SHORT = {"Florentine families": "Florence", "Les Misérables": "Les Mis."}


def plot_axis(results, path):
    fig, axes = plt.subplots(len(results), 4, figsize=(20, 4.6 * len(results)), squeeze=False,
                             gridspec_kw=dict(hspace=0.45, wspace=0.5))
    for r, res in enumerate(results):
        for f, fam in enumerate(FAMS):
            T, B0, B1, R = res["axis"][fam]
            edges = np.r_[T[0] * 1.08, np.sqrt(T[:-1] * T[1:]), T[-1] / 1.08]
            for j, (B, lab) in enumerate(((B0, "β₀"), (B1, "β₁"))):
                ax = axes[r, 2 * f + j]
                cmap, norm = _cmap(B.max())
                im = ax.pcolormesh(edges, np.arange(7) - 0.5, B, cmap=cmap, norm=norm, shading="flat")
                if j == 0:
                    ii, kk = np.nonzero(R >= 2)
                    ax.scatter(T[kk], ii, s=24, color="#f47230", zorder=3, lw=0)
                ax.set_xscale("log")
                ax.set_xlim(edges[0], edges[-1])
                tk = [x for x in (0.5, 1, 2, 5, 10, 20, 50) if edges[-1] <= x <= edges[0]]
                ax.set_xticks(tk)
                ax.set_xticklabels([f"{x:g}" for x in tk])
                ax.xaxis.set_minor_locator(plt.NullLocator())
                ax.set_yticks(range(6))
                ax.set_yticklabels(PLAB[fam], fontsize=7)
                ax.tick_params(labelsize=7, colors=INK_2, length=0)
                for s in ax.spines.values():
                    s.set_visible(False)
                _colorbar(fig, ax, im, int(B.max()))
                ax.set_title(f"{FAMLAB[fam]} {lab}", loc="left", fontsize=10)
                if 2 * f + j == 0:
                    ax.set_ylabel(f"{SHORT.get(res['title'], res['title'])}\n{PSYM[fam]}", fontsize=10, color=INK)
                else:
                    ax.set_ylabel(PSYM[fam], fontsize=8)
                if r == len(results) - 1:
                    ax.set_xlabel("t, tight scale (log) →", fontsize=8)
    fig.suptitle("Parameter-axis bifiltrations {v : c_α(v) ≥ t}: Hilbert functions β₀ and β₁ "
                 "(orange dot: two or more components that stay separate at the next α)",
                 x=0.01, ha="left", fontsize=13, y=1.0)
    fig.savefig(path, dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def plot_joint(results, path):
    fig, axes = plt.subplots(len(results), 4, figsize=(20, 5.2 * len(results)), squeeze=False,
                             gridspec_kw=dict(hspace=0.45, wspace=0.6))
    for r, res in enumerate(results):
        for f, fam in enumerate(FAMS):
            S, T, B0, B1 = res["joint"][fam]
            se = np.r_[1.0, (S[:-1] + S[1:]) / 2, 0.0]
            te = np.r_[1.0, (T[:-1] + T[1:]) / 2, 0.0]
            for j, (B, lab) in enumerate(((B0, "β₀"), (B1, "β₁"))):
                ax = axes[r, 2 * f + j]
                cmap, norm = _cmap(B.max())
                im = ax.pcolormesh(se, te, B, cmap=cmap, norm=norm, shading="flat")
                ax.plot([1, 0], [1, 0], color=INK_2, lw=0.8, ls="--")
                ax.set_xlim(1, 0)
                ax.set_ylim(1, 0)
                ax.set_aspect("equal")
                ax.tick_params(labelsize=7, colors=INK_2, length=0)
                for s in ax.spines.values():
                    s.set_visible(False)
                _colorbar(fig, ax, im, int(B.max()))
                ax.set_title(f"{FAMLAB[fam]} {lab}", loc="left", fontsize=10)
                p = PSYM[fam]
                ax.set_xticks([1, 0.5]); ax.set_yticks([0, 0.5, 1])
                ax.set_xlabel(f"s at {p} = {PLAB[fam][0]}", fontsize=8)
                ax.set_ylabel((f"{SHORT.get(res['title'], res['title'])}\n" if 2 * f + j == 0 else "") + f"t at {p} = {PLAB[fam][-1]}",
                              fontsize=8 if 2 * f + j else 10, color=INK if 2 * f + j == 0 else INK_2)
    fig.suptitle("Joint-threshold bifiltrations {v : c_α₁(v) ≥ s, c_α₆(v) ≥ t} (value-normalized): "
                 "Hilbert functions β₀ and β₁; dashed line = diagonal s = t",
                 x=0.01, ha="left", fontsize=13, y=1.0)
    fig.savefig(path, dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def analyze(key, G, names, title):
    nodes = sorted(G)
    res = dict(key=key, title=title, names=names, G=G, axis={}, joint={}, cons={})
    print(f"\n######## {title}: n = {G.number_of_nodes()}, m = {G.number_of_edges()}")
    for fam in FAMS:
        _, W = resolvent(G, fam)
        assert (np.diff(W, axis=1) >= -1e-12).all(), "resolvent centrality should be monotone in alpha"
        C, anchor = tight(W)
        V = W / W.max(axis=0)
        viol = int((np.diff(V, axis=1) < -1e-12).sum())
        nest_rows = [bool((np.diff(V, axis=1)[:, i] >= -1e-12).all()) for i in range(5)]
        T, B0, B1, R = res["axis"][fam] = axis_invariants(G, nodes, C)
        multi = [(B0[i] >= 2).sum() for i in range(5)]
        surv = [(R[i] >= 2).sum() for i in range(5)]
        print(f"[{fam}] value-normalization nesting violations {viol}/{5 * len(nodes)} (nested steps {nest_rows});"
              f" tight scale max {C.max(axis=0).round(2).tolist()}; anchors {[names[nodes[a]] for a in anchor]}")
        print(f"   multi-component thresholds per row {[(B0[i] >= 2).sum() for i in range(6)]}; "
              f"max beta0 per row {B0.max(axis=1).tolist()}; rival survives to next alpha {surv} of {multi}")
        res["joint"][fam] = joint_invariants(G, nodes, V)
        S, Tj, J0, J1 = res["joint"][fam]
        diag_multi = int(((J0 >= 2)).sum())
        print(f"   joint (α1, α6): beta0>=2 at {diag_multi}/{J0.size} grid points; max beta0 {J0.max()}; "
              f"max beta1 {J1.max()} (cycle rank {G.number_of_edges() - G.number_of_nodes() + 1})")
        res["cons"][fam] = pd.Series(V.min(axis=1), index=nodes)
        res.setdefault("V", {})[fam] = V
        rows = pd.DataFrame({f"{fam}{i}": pd.Series(V[:, i], index=nodes) for i in range(6)})
        rows["cons"] = res["cons"][fam]
        rr = cct.diagrams(G, rows)
        bd = [[round(gudhi.bottleneck_distance(rr["cons"]["rank"][d], rr[f"{fam}{i}"]["rank"][d]), 3)
               for i in range(6)] for d in (0, 1)]
        top = pd.Series(V.min(axis=1), index=nodes).nlargest(4)
        print(f"   consensus: H0 bars {len(rr['cons']['bars'])}; top {[names[v] for v in top.index]}; "
              f"bottleneck (rank) to each alpha H0 {bd[0]} H1 {bd[1]}")
        res.setdefault("cons_bd", {})[fam] = bd
    md = matching_distance(G, nodes, res["V"]["katz"], res["V"]["pagerank"])
    cons = pd.DataFrame(res["cons"])
    res["cons_df"], res["rf"] = cons, cct.diagrams(G, cons)
    cb = [gudhi.bottleneck_distance(res["rf"]["katz"]["value"][d], res["rf"]["pagerank"]["value"][d]) for d in (0, 1)]
    res["md"], res["cb"] = md, cb
    print(f"matching distance Katz vs PageRank joint bifiltrations H0 {md[0]:.3f} H1 {md[1]:.3f}; "
          f"consensus-slice bottleneck (value) H0 {cb[0]:.3f} H1 {cb[1]:.3f}")
    return res



# ---------------------------------------------------------------------------
# One figure per finding (Figures 41-44)
# ---------------------------------------------------------------------------
COMP = ["#257de0", "#8a5cd1", "#1baf7a"]
ADDED, FAINT = "#f47230", "#d9d9d9"


def _components(G, nodes, mask):
    H = G.subgraph([nodes[j] for j in np.flatnonzero(mask)])
    return sorted(nx.connected_components(H), key=lambda c: -len(c))


def plot_rival_steps(res, G, path):
    """Finding 1: one karate panel per alpha step and family: components of X(t, a_i) and
    the nodes that X(t, a_{i+1}) adds at the same threshold."""
    nodes = sorted(G)
    pos = nx.kamada_kawai_layout(G)
    fig, axall = plt.subplots(4, 3, figsize=(19, 26), gridspec_kw=dict(hspace=0.35, wspace=0.05))
    for f, fam in enumerate(FAMS):
        _, W = resolvent(G, fam)
        C, _ = tight(W)
        T, B0, B1, R = res["axis"][fam]
        for i in range(5):
            ax = axall[2 * f + i // 3, i % 3]
            ks = np.flatnonzero(B0[i] >= 2)
            surv = [k for k in ks if R[i, k] >= 2]
            k = surv[0] if surv else ks[np.argmax([(C[:, i] >= T[kk]).sum() for kk in ks])]
            t = T[k]
            a, b = C[:, i] >= t, C[:, i + 1] >= t
            comps = _components(G, nodes, a)
            col = {v: COMP[c % 3] for c, cc in enumerate(comps) for v in cc}
            added = [nodes[j] for j in np.flatnonzero(b & ~a)]
            Hb = G.subgraph([nodes[j] for j in np.flatnonzero(b)])
            nx.draw_networkx_edges(G, pos, ax=ax, edge_color=FAINT, width=0.6)
            nx.draw_networkx_edges(Hb, pos, ax=ax, edge_color="#555555", width=1.4)
            rest = [v for v in G if v not in col and v not in added]
            nx.draw_networkx_nodes(G, pos, nodelist=rest, ax=ax, node_size=110, node_color="white",
                                   edgecolors="#bdbdbd", linewidths=0.8)
            nx.draw_networkx_nodes(G, pos, nodelist=added, ax=ax, node_size=400, node_color=ADDED,
                                   edgecolors="white", linewidths=1.2)
            nx.draw_networkx_nodes(G, pos, nodelist=list(col), ax=ax, node_size=520,
                                   node_color=[col[v] for v in col], edgecolors="white", linewidths=1.2)
            lab = {v: str(v) for v in list(col) + added}
            nx.draw_networkx_labels(G, pos, labels=lab, ax=ax, font_size=7, font_color="white")
            rk = h0_rank(G, nodes, a, b)
            verdict = "stay separate" if rk >= 2 else ("merged by " + ", ".join(map(str, added[:3]))
                                                       + ("…" if len(added) > 3 else ""))
            ax.set_title(f"{FAMLAB[fam]}, {PSYM[fam]} {PLAB[fam][i]} → {PLAB[fam][i + 1]}\n{len(comps)} components → {verdict}",
                         fontsize=9.5, loc="left", color=INK)
            ax.set_axis_off()
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker="o", ls="", ms=9, color=COMP[0], label="component 1 of X(t, αᵢ)"),
         Line2D([], [], marker="o", ls="", ms=9, color=COMP[1], label="component 2 of X(t, αᵢ)"),
         Line2D([], [], marker="o", ls="", ms=8, color=ADDED, label="added in X(t, αᵢ₊₁), same t"),
         Line2D([], [], color="#555555", lw=1.4, label="edges of X(t, αᵢ₊₁)")]
    for f in range(2):
        axall[2 * f + 1, 2].set_axis_off()
    axall[1, 2].legend(handles=h, loc="center left", frameon=False, fontsize=10)
    axall[3, 2].legend(handles=h, loc="center left", frameon=False, fontsize=10)
    fig.suptitle("Karate club: do the two faction components survive one step in the parameter? "
                 "(tight scale, same threshold t)", x=0.01, ha="left", fontsize=14, y=1.0)
    fig.savefig(path, dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def plot_survival(results, path):
    """Finding 2: fraction of multi-component thresholds whose rival components survive the next step."""
    fig, axes = plt.subplots(2, 2, figsize=(17, 13), sharey=True, gridspec_kw=dict(hspace=0.45, wspace=0.12))
    axes = axes.ravel()
    famcol = {"katz": "#257de0", "pagerank": "#f47230"}
    x = np.arange(5)
    for ax, res in zip(axes, results):
        anymulti = False
        for f, fam in enumerate(FAMS):
            T, B0, B1, R = res["axis"][fam]
            multi = np.array([(B0[i] >= 2).sum() for i in range(5)])
            surv = np.array([(R[i] >= 2).sum() for i in range(5)])
            anymulti |= multi.sum() > 0
            frac = np.where(multi > 0, surv / np.maximum(multi, 1), 0)
            xx = x + (f - 0.5) * 0.38
            ax.bar(xx, frac, width=0.34, color=famcol[fam], label=FAMLAB[fam], zorder=2)
            for xi, s, m in zip(xx, surv, multi):
                ax.text(xi, max(s / max(m, 1), 0) + 0.02, f"{s}/{m}" if m else "–", ha="center",
                        va="bottom", fontsize=7, color=INK_2, rotation=90)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{i + 1}→{i + 2}" for i in range(5)], fontsize=8)
        ax.set_xlabel("parameter step", fontsize=8)
        ax.set_ylim(0, 1.45)
        ax.set_title(res["title"], loc="left", fontsize=11)
        cct.style(ax)
        if not anymulti:
            ax.text(2, 0.5, "one component at\nevery (t, α)", ha="center", va="center", fontsize=9, color=INK_2)
    axes[0].set_ylabel("fraction that stay separate", fontsize=9)
    axes[2].set_ylabel("fraction that stay separate", fontsize=9)
    axes[0].legend(frameon=False, fontsize=9, loc="upper left", ncol=2)
    fig.suptitle("Rival components survive a parameter step under PageRank, never under Katz "
                 "(labels: surviving / multi-component thresholds)", x=0.01, ha="left", fontsize=13, y=1.02)
    fig.savefig(path, dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def plot_normalization(results, G, path):
    """Finding 3: resolvent scores are monotone in alpha; max-normalized scores are not."""
    nodes = sorted(G)
    _, W = resolvent(G, "katz")
    V = W / W.max(axis=0)
    fig = plt.figure(figsize=(17, 14))
    gsn = fig.add_gridspec(2, 2, hspace=0.42, wspace=0.28)
    axes = [fig.add_subplot(gsn[0, 0]), fig.add_subplot(gsn[0, 1]), fig.add_subplot(gsn[1, :])]
    x = np.arange(6)
    hi = {0: "#257de0", 33: "#8a5cd1", 2: "#1baf7a", 11: "#3a3a3a"}
    for ax, M, lab in ((axes[0], W, "(a) unnormalized w(v; α)"), (axes[1], V, "(b) normalized c(v; α)/max c")):
        for j, v in enumerate(nodes):
            if v in hi:
                continue
            for s in range(5):
                dec = M[j, s + 1] < M[j, s] - 1e-12
                ax.plot(x[s:s + 2], M[j, s:s + 2], color="#d1453b" if dec else "#c4c4c4", lw=0.9, alpha=0.9)
        for v, c in hi.items():
            j = nodes.index(v)
            ax.plot(x, M[j], color=c, lw=2.6, marker="o", ms=6, label=f"node {v}")
        ax.set_xticks(x)
        ax.set_xticklabels(PLAB["katz"], fontsize=8, rotation=45)
        ax.set_xlabel("Katz attenuation αλ₁", fontsize=9)
        ax.set_title(lab, loc="left", fontsize=11)
        cct.style(ax)
    axes[0].set_yscale("log")
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    axes[1].plot([], [], color="#d1453b", lw=1.2, label="a score that falls")
    axes[1].legend(frameon=False, fontsize=8, loc="lower left", ncol=2, columnspacing=0.8, handlelength=1.2)
    axes[1].set_ylim(-0.45, 1.05)
    ax = axes[2]
    xs = np.arange(len(results))
    for f, fam in enumerate(FAMS):
        fr = []
        for res in results:
            Vf = res["V"][fam]
            fr.append((np.diff(Vf, axis=1) < -1e-12).mean())
        ax.bar(xs + (f - 0.5) * 0.38, fr, width=0.34, color=["#257de0", "#f47230"][f], label=FAMLAB[fam], zorder=2)
        for xi, v in zip(xs + (f - 0.5) * 0.38, fr):
            ax.text(xi, v + 0.01, f"{100 * v:.0f}%", ha="center", va="bottom", fontsize=8, color=INK_2)
    ax.set_xticks(xs)
    ax.set_xticklabels([r["title"] for r in results], fontsize=9)
    ax.set_ylim(0, 1.25)
    ax.set_title("(c) node–step pairs whose normalized score falls", loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=8, loc="upper left", ncol=2)
    cct.style(ax)
    fig.suptitle("Normalization breaks the nesting in α: (a) Katz on the karate club before and (b) after "
                 "dividing by the maximum; (c) all networks", x=0.01, ha="left", fontsize=13, y=1.02)
    fig.savefig(path, dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def plot_consensus_networks(results, path):
    """Finding 4: consensus score on the karate club and Florence, with the components at the
    threshold where the consensus filtration has the most components."""
    pick = [r for r in results if r["key"] in ("karate", "florentine")]
    fig, axes = plt.subplots(len(pick), 2, figsize=(18, 9.5 * len(pick)), gridspec_kw=dict(hspace=0.2, wspace=0.05))
    for r, res in enumerate(pick):
        G = res["G"]
        nodes = sorted(G)
        pos = nx.kamada_kawai_layout(G)
        for f, fam in enumerate(FAMS):
            ax = axes[r, f]
            c = res["cons"][fam]
            bars = res["rf"][fam]["bars"]
            fin = [(b, d) for _, b, d in bars if np.isfinite(d)]
            # threshold inside the most persistent finite bar, maximizing component count
            T = np.unique(c.values)[::-1]
            k = max(T, key=lambda t: (betti(G, nodes, (c >= t).values)[0], (c >= t).sum()))
            a = (c >= k).values
            comps = _components(G, nodes, a)
            OUT = ["#f47230", "#8a5cd1", "#1baf7a"]
            col = {v: OUT[i % 3] for i, cc in enumerate(comps) for v in cc}
            nx.draw_networkx_edges(G, pos, ax=ax, edge_color=FAINT, width=0.8)
            nx.draw_networkx_edges(G.subgraph(col), pos, ax=ax, edge_color="#555555", width=1.6)
            vmax = c.max()
            sizes = [140 + 1500 * (c[v] / vmax) ** 2 for v in G]
            fill = [plt.get_cmap(LinearSegmentedColormap.from_list("q", RAMP[1:]))(c[v] / vmax) for v in G]
            nx.draw_networkx_nodes(G, pos, ax=ax, node_size=sizes, node_color=fill,
                                   edgecolors=[col.get(v, "white") for v in G],
                                   linewidths=[4.0 if v in col else 0.8 for v in G])
            names = res["names"]
            lab = {v: str(names[v]) for v in G if v in col or c[v] >= np.quantile(c, 0.7) or G.number_of_nodes() <= 16}
            for v, s in lab.items():
                x, y = pos[v]
                ax.text(x, y + 0.075, s, ha="center", va="bottom", fontsize=8 if len(s) > 3 else 8.5,
                        color=INK if v in col else INK_2)
            top = c.sort_values(ascending=False).index[:3]
            ax.set_title(f"({'abcd'[2 * r + f]}) {res['title']}, {FAMLAB[fam]} consensus\n"
                         f"{len(comps)} components at {k:.2f}\n"
                         f"top: {', '.join(str(names[v]) for v in top)}", loc="left", fontsize=10.5)
            ax.set_axis_off()
            ax.margins(0.08)
    fig.suptitle("Importance robust to the parameter: consensus score (fill and size) and the rival components "
                 "of the consensus filtration (outlined)", x=0.01, ha="left", fontsize=13, y=1.0)
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def finding_figures(results, out):
    for res in results:
        if "G" not in res:
            raise ValueError("analyze() must store G")
    kar = next(r for r in results if r["key"] == "karate")
    plot_rival_steps(kar, kar["G"], out / "multiparam_rival_steps.png")
    plot_survival(results, out / "multiparam_survival.png")
    plot_normalization(results, kar["G"], out / "multiparam_normalization.png")
    plot_consensus_networks(results, out / "multiparam_consensus_networks.png")

if __name__ == "__main__":
    out = Path("figures")
    out.mkdir(exist_ok=True)
    results = [analyze(*net) for net in networks()]
    plot_axis(results, out / "multiparam_axis_hilbert.png")
    plot_joint(results, out / "multiparam_joint_hilbert.png")
    aft.plot_fstar_barcodes(results, out / "multiparam_consensus_barcodes.png", key="cons_df",
                            xlabel="consensus score (decreasing →)",
                            suptitle="Consensus filtrations (diagonal of the six-parameter multifiltration): "
                                     "H₀ (blue) and H₁ (gray) barcodes",
                            show_levels=False)
    finding_figures(results, out)
    print("\nSaved figures to", out.resolve())
