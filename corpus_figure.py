"""Figure: role profiles across the corpus (run corpus_roles.py and corpus_nulls.py first)."""
from pathlib import Path

import numpy as np
import pandas as pd

import figstyle  # noqa: F401
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

from node_roles import COLOR, LABEL

R = ["initiator", "extender", "closer", "merger", "merger+closer"]
M = ["degree", "kshell", "subgraph", "eigenvector", "katz", "pagerank", "closeness", "betweenness",
     "current_flow_betweenness"]
MLAB = {"degree": "degree", "kshell": "k-shell", "subgraph": "subgraph", "eigenvector": "eigenvector",
        "katz": "Katz", "pagerank": "PageRank", "closeness": "closeness", "betweenness": "betweenness",
        "current_flow_betweenness": "current-flow btw."}
DOM_ORDER = ["social", "information", "biological", "technological"]
DCOL = {"social": "#00a888", "information": "#d28e05", "biological": "#e24d8b", "technological": "#6a4ce2"}
NLAB = {"ca_grqc": "GR-QC collab.", "celegans_neural": "C. elegans neural", "yeast_ppi": "yeast PPI",
        "power_grid": "power grid", "s838_circuit": "s838 circuit", "web_edu": "web (edu)", "lesmis": "Les Mis.",
        "netscience": "netscience", "adjnoun": "adj.–noun"}


def main(out=Path("figures"), data=Path("corpus")):
    df = pd.read_csv(data / "role_profiles.csv")
    nl = pd.read_csv(data / "null_profiles.csv")
    info = df.drop_duplicates("network").set_index("network")
    order = sorted(info.index, key=lambda k: (DOM_ORDER.index(info.loc[k, "domain"]), info.loc[k, "mean_degree"]))
    labels = [f"{NLAB.get(k, k)}" for k in order]

    fig = plt.figure(figsize=(17, 19))
    gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 1.15], height_ratios=[1, 0.75], wspace=0.3, hspace=0.32)
    gb = gs[1, :].subgridspec(1, 2, width_ratios=[1.25, 1], wspace=0.35)
    y = np.arange(len(order))[::-1]
    for j, d in enumerate(("top", "bottom")):
        ax = fig.add_subplot(gs[0, j])
        s = df[(df.measure == "pagerank") & (df.direction == d)].set_index("network").loc[order]
        left = np.zeros(len(order))
        for r in R:
            kw = dict(color=COLOR[r], height=0.8)
            if r == "merger+closer":
                kw.update(edgecolor="#3d444d", hatch="////", lw=0)
            ax.barh(y, 100 * s[r].values, left=left, label=LABEL[r], **kw)
            left += 100 * s[r].values
        ax.set_yticks(y)
        ax.set_yticklabels(labels if j == 0 else [""] * len(order), fontsize=7.5)
        ax.set_xlim(0, 100)
        ax.set_xlabel("% of nodes", fontsize=8)
        ax.set_title(f"({'ab'[j]}) PageRank, {d}-first", fontsize=8.5, loc="left")
        for b in np.cumsum([sum(info.loc[order, "domain"] == dm) for dm in DOM_ORDER])[:-1]:
            ax.axhline(len(order) - b - 0.5, color="black", lw=1)
        ax.tick_params(labelsize=7)
        if j == 0:
            for t, k in zip(ax.get_yticklabels(), order):
                t.set_color(DCOL[info.loc[k, "domain"]]); t.set_fontweight("bold")
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=5, frameon=False, fontsize=8, bbox_to_anchor=(0.33, 0.47))

    # (c) observed minus degree-preserving null, PageRank
    ax = fig.add_subplot(gs[0, 2])
    s = nl[nl.measure == "pagerank"].pivot_table(index="network", columns=["direction", "role"], values="diff")
    cols = [("top", r) for r in R] + [("bottom", r) for r in R]
    A = 100 * s.loc[order, cols].values
    v = np.nanmax(np.abs(A))
    im = ax.imshow(A, cmap="RdBu_r", norm=TwoSlopeNorm(0, -v, v), aspect="auto")
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([""] * len(order))
    short = {"initiator": "init.", "extender": "ext.", "closer": "clos.", "merger": "merg.", "merger+closer": "m+c"}
    ax.set_xticks(range(10))
    ax.set_xticklabels([short[r] for _, r in cols], rotation=90, fontsize=7)
    ax.axvline(4.5, color="black", lw=1)
    ax.set_xlabel("top-first          bottom-first", fontsize=8)
    for b in np.cumsum([sum(info.loc[order, "domain"] == dm) for dm in DOM_ORDER])[:-1]:
        ax.axhline(b - 0.5, color="black", lw=1)
    for i in range(A.shape[0]):
        for k in range(A.shape[1]):
            if abs(A[i, k]) >= 5:
                ax.text(k, i, f"{A[i, k]:+.0f}", ha="center", va="center", fontsize=5.5,
                        color="white" if abs(A[i, k]) > 0.6 * v else "black")
    ax.set_title("(c) PageRank, observed − rewired (points)", fontsize=8.5, loc="left")
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.02)
    cb.ax.tick_params(labelsize=6.5)

    # (d) distance between measures' role profiles, averaged over networks
    ax = fig.add_subplot(gb[0, 0])
    D = np.zeros((len(M), len(M)))
    for net, g in df.groupby("network"):
        V = {m: np.concatenate([g[(g.measure == m) & (g.direction == d)][R].values[0] for d in ("top", "bottom")])
             for m in M}
        D += np.array([[0.5 * np.abs(V[a] - V[b]).sum() for b in M] for a in M])
    D /= df.network.nunique()
    im = ax.imshow(D, cmap="Blues", vmin=0)
    ax.set_xticks(range(len(M)))
    ax.set_yticks(range(len(M)))
    ax.set_xticklabels([MLAB[m] for m in M], rotation=90, fontsize=7)
    ax.set_yticklabels([MLAB[m] for m in M], fontsize=7)
    for i in range(len(M)):
        for k in range(len(M)):
            ax.text(k, i, f"{D[i, k]:.2f}"[1:] if D[i, k] < 1 else "1", ha="center", va="center", fontsize=5.5,
                    color="white" if D[i, k] > 0.6 * D.max() else "black")
    ax.set_title("(d) Distance between measures' role profiles", fontsize=8.5, loc="left")
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.ax.tick_params(labelsize=6.5)
    # (e) networks embedded by their role profiles (all measures but k-shell, both directions)
    ax = fig.add_subplot(gb[0, 1])
    feats = []
    for k in order:
        g = df[df.network == k]
        feats.append(np.concatenate([g[(g.measure == m) & (g.direction == d)][R].values[0]
                                     for m in M if m != "kshell" for d in ("top", "bottom")]))
    X = np.array(feats); X = X - X.mean(0)
    U, S_, Vt = np.linalg.svd(X, full_matrices=False)
    P = U[:, :2] * S_[:2]
    ev = S_ ** 2 / (S_ ** 2).sum()
    for (x_, y_), k in zip(P, order):
        dm = info.loc[k, "domain"]
        ax.scatter(x_, y_, s=90, color=DCOL[dm], edgecolor="white", zorder=3)
        ax.annotate(NLAB.get(k, k), (x_, y_), fontsize=6.5, xytext=(4, 3), textcoords="offset points", color=DCOL[dm])
    ax.set_xlabel(f"PC1 ({100 * ev[0]:.0f}% of variance)", fontsize=8)
    ax.set_ylabel(f"PC2 ({100 * ev[1]:.0f}%)", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.set_title("(e) Networks by role profile", fontsize=8.5, loc="left")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    load = pd.Series(Vt[0], index=[f"{m}|{d}|{r}" for m in M if m != "kshell" for d in ("top", "bottom") for r in R])
    load.groupby(lambda i: i.split("|", 1)[1]).mean().sort_values().to_csv(data / "pc1_loadings.csv")
    pd.DataFrame(P, index=order, columns=["PC1", "PC2"]).to_csv(data / "network_pcs.csv")
    fig.savefig(out / "corpus_roles.png", dpi=200)
    plt.close(fig)
    pd.DataFrame(D, index=M, columns=M).round(3).to_csv(data / "measure_profile_distance.csv")


if __name__ == "__main__":
    main()
