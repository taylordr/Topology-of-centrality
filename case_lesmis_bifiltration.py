"""Section 5.3, extending Section 4.3: PageRank bifiltrations of Les Misérables.

Rows are the six teleportation probabilities tau = 1 - alpha of Section 4.3.
(a) Hilbert function beta_1 of the parameter-axis bifiltration on the tight scale
    (unnormalized PageRank w = (I - alpha A D^-1)^-1 1 is monotone in alpha, so the
    sets nest as tau decreases);
(b) beta_1 of the joint-threshold bifiltration of the two extreme values of tau;
(c) H0 and H1 barcodes of the consensus filtration (minimum over the six values of
    PageRank / max) next to the barcodes at the two extreme values of tau.

Writes ``figures/case_lesmis_bifiltration.png``.
"""
from pathlib import Path

import gudhi
import figstyle  # noqa: F401  (2x fonts, no suptitles)
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

import compare_centralities_tda as cct
import multiparam_tda as mp
import network_compare_tda as ncd
from direction_tda import diagram, rank_filtration

BLUE, GRAY, INK, INK2 = "#257de0", "#7a7a7a", "#191919", "#666666"
TAUS = [1 - a for a in mp.PR_ALPHAS]


def main(path):
    G, nm = ncd.load("lesmis")
    names = dict(enumerate(nm))
    nodes = sorted(G)
    _, W = mp.resolvent(G, "pagerank")
    C, anchor = mp.tight(W)
    T, B0, B1, R = mp.axis_invariants(G, nodes, C)
    V = W / W.max(axis=0)
    S, Tj, J0, J1 = mp.joint_invariants(G, nodes, V)
    cons = pd.Series(V.min(axis=1), index=nodes)
    fig = plt.figure(figsize=(18, 17))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 0.85], wspace=0.42, hspace=0.38)
    ax = fig.add_subplot(gs[0, 0])
    edges = np.r_[T[0] * 1.08, np.sqrt(T[:-1] * T[1:]), T[-1] / 1.08]
    im = ax.pcolormesh(edges, np.arange(7) - 0.5, B1, cmap="Blues", shading="flat")
    ax.set_xscale("log")
    ax.set_xlim(edges[0], edges[-1])
    tk = [x for x in (0.5, 1, 2, 5, 10, 20, 50) if edges[-1] <= x <= edges[0]]
    ax.set_xticks(tk)
    ax.set_xticklabels([f"{x:g}" for x in tk])
    ax.xaxis.set_minor_locator(plt.NullLocator())
    ax.set_yticks(range(6))
    ax.set_yticklabels([f"{t:.2g}" for t in TAUS])
    ax.set_ylabel("τ")
    ax.invert_yaxis()
    ax.set_xlabel("threshold t, tight scale (log) →")
    fig.colorbar(im, ax=ax, fraction=0.05, pad=0.02).set_label("β₁")
    ax.set_title("(a) Parameter axis: β₁(t, τ)", loc="left", fontsize=10.5)
    ax = fig.add_subplot(gs[0, 1])
    se = np.r_[1.0, (S[:-1] + S[1:]) / 2, 0.0]
    te = np.r_[1.0, (Tj[:-1] + Tj[1:]) / 2, 0.0]
    im = ax.pcolormesh(se, te, J1, cmap="Blues", shading="flat")
    ax.plot([1, 0], [1, 0], color=INK2, lw=0.8, ls="--")
    ax.set_xlim(1, 0)
    ax.set_ylim(1, 0)
    ax.set_aspect("equal")
    ax.set_xticks([1, 0.75, 0.5, 0.25]); ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_xlabel(f"s (threshold at τ = {TAUS[0]:.2g})")
    ax.set_ylabel(f"t (threshold at τ = {TAUS[-1]:.2g})")
    fig.colorbar(im, ax=ax, fraction=0.05, pad=0.02).set_label("β₁")
    ax.set_title("(b) Joint thresholds: β₁(s, t)", loc="left", fontsize=10.5)
    ax = fig.add_subplot(gs[1, :])
    rows = [(f"τ = {TAUS[0]:.2g}", V[:, 0]), ("consensus", cons.values), (f"τ = {TAUS[-1]:.2g}", V[:, 5])]
    y = 0
    out = {}
    for lab, vals in rows:
        c = pd.Series(vals, index=nodes)
        iv, bars = diagram(G, rank_filtration(G, c, True))
        out[lab] = iv
        ax.text(0.0, y - 0.55, lab, ha="left", va="bottom", fontsize=9.5, weight="bold")
        for v, b, d, j in bars:
            ax.plot([b, 1.0], [y, y], color=BLUE, lw=3)
            ax.text(b + 0.012, y - 0.2, names[v], fontsize=8, color=INK2, va="bottom")
        h1 = np.sort(iv[1][:, 0])
        ax.vlines(h1, y + 0.25, y + 1.0, color=GRAY, lw=0.6)
        y += 2.3
    ax.set_xlim(0, 1)
    ax.set_ylim(y - 1.0, -1.2)
    ax.set_yticks([])
    ax.set_xlabel("fraction of characters present →")
    ax.set_title("(c) H₀ bar (blue) and H₁ births (gray ticks)", loc="left", fontsize=10.5)
    cct.style(ax)
    fig.suptitle("Les Misérables: PageRank bifiltrations across the teleportation probability τ", x=0.01,
                 ha="left", fontsize=14, y=1.02)
    fig.savefig(path, dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    d = {k: [gudhi.bottleneck_distance(out["consensus"][dim], out[k][dim]) for dim in (0, 1)] for k in out}
    top = cons.sort_values(ascending=False).index[:6]
    print("max beta0", B0.max(), "beta1 max", B1.max(), "tight max", C.max(axis=0).round(2).tolist())
    print("rows (tau) where beta1 first > 0 at threshold:", [float(T[np.argmax(B1[i] > 0)]) for i in range(6)])
    print("consensus top", [names[v] for v in top], "distances consensus vs", {k: np.round(v, 3).tolist() for k, v in d.items()})
    # how many characters enter before the first cycle, per tau (rank axis)
    for i, t in enumerate(TAUS):
        iv, _ = diagram(G, rank_filtration(G, pd.Series(V[:, i], index=nodes), True))
        print(f"tau {t:.2g}: first H1 birth at fraction {iv[1][:, 0].min():.3f}, median {np.median(iv[1][:, 0]):.3f}")


if __name__ == "__main__":
    main(Path("figures") / "case_lesmis_bifiltration.png")
