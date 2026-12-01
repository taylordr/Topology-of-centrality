"""Role-count panels: how many nodes of each topological role have entered as a
centrality filtration unfolds (see node_roles.py for the roles).

Running this file adds a row of role-count panels to the case-study figures
of Section 4 (it rewrites figures/case_karate_degree.png,
figures/case_florence_hub_bridge.png and figures/case_lesmis_pagerank.png,
so run case_studies.py first). node_roles.py draws the panels of the
role figure itself with ``role_count_panel``.
"""
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

import figstyle  # noqa: F401
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from PIL import Image

from node_roles import ROLES, COLOR, LABEL, node_roles

ORDER = ["initiator", "extender", "closer", "merger", "merger+closer"]   # bottom to top


def role_counts(G, score, top_first=True):
    """Cumulative number of nodes of each role after each node enters (strict order)."""
    roles = node_roles(G, score, top_first)
    order = sorted(G, key=lambda v: ((-score[v]) if top_first else score[v], v))
    rows, cum = [], dict.fromkeys(ORDER, 0)
    for v in order:
        cum[roles[v][0]] += 1
        rows.append(dict(cum))
    return pd.DataFrame(rows)


def role_count_panel(ax, G, score, top_first=True, title="", ylabel=True, xlabel="fraction of nodes entered"):
    df = role_counts(G, score, top_first)
    n = len(df)
    q = np.arange(1, n + 1) / n
    xs = np.concatenate([[0], q])
    base = np.zeros(n + 1)
    for r in ORDER:
        y = np.concatenate([[0], df[r].values])
        top = base + y
        kw = dict(step="post", lw=0)
        if r == "merger+closer":
            ax.fill_between(xs, base, top, facecolor=COLOR[r], edgecolor="#3d444d", hatch="////", **kw)
        else:
            ax.fill_between(xs, base, top, color=COLOR[r], **kw)
        base = top
    ax.set_xlim(0, 1)
    ax.set_ylim(0, n)
    ax.set_title(title, fontsize=8, loc="left")
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=7)
    if ylabel:
        ax.set_ylabel("nodes entered", fontsize=7)
    ax.tick_params(labelsize=6.5)
    from matplotlib.ticker import MaxNLocator
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
    ax.set_xticks([0, 0.5, 1])
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    return df


def legend_handles():
    hs = []
    for r in ORDER:
        if r == "merger+closer":
            hs.append(Patch(facecolor=COLOR[r], edgecolor="#3d444d", hatch="////", label=LABEL[r]))
        else:
            hs.append(Patch(facecolor=COLOR[r], label=LABEL[r]))
    return hs


def role_row(panels, width_px, letter, path, height_in=3.4, dpi=200, letters_each=True, legend=True, row_title=None):
    """panels: list of (G, score, top_first, title). Writes a row image width_px wide."""
    k = len(panels)
    fig, axs = plt.subplots(1, k, figsize=(width_px / dpi, height_in), squeeze=False)
    for j, (G, score, top, title) in enumerate(panels):
        ax = axs[0, j]
        if letters_each:
            title = f"({chr(ord(letter) + j)}) {title}"
        role_count_panel(ax, G, score, top, title, ylabel=(j == 0),
                         xlabel="fraction entered" if k > 4 else "fraction of nodes entered")
    if legend:
        fig.legend(handles=legend_handles(), loc="lower center", ncol=5, frameon=False, fontsize=7.5,
                   bbox_to_anchor=(0.5, -0.04))
    if row_title:
        fig.text(0.02, 0.97, (f"({letter}) " if not letters_each else "") + row_title, fontsize=8.5, va="top")
    fig.subplots_adjust(wspace=0.28 if k > 4 else 0.22, bottom=0.3 if legend else 0.2, top=0.8, left=0.06, right=0.98)
    fig.savefig(path, dpi=dpi, facecolor="white", bbox_inches=None)
    plt.close(fig)


def append_row(base_png, row_png, out_png=None, gap=20):
    a = Image.open(base_png).convert("RGB")
    b = Image.open(row_png).convert("RGB")
    if b.width != a.width:
        b = b.resize((a.width, round(b.height * a.width / b.width)), Image.LANCZOS)
    out = Image.new("RGB", (a.width, a.height + gap + b.height), "white")
    out.paste(a, (0, 0))
    out.paste(b, (0, a.height + gap))
    out.save(out_png or base_png)


def main(fig_dir=Path("figures")):
    from karate_centrality import compute_karate_centralities
    import direction_tda as dt
    import network_compare_tda as ncd

    def cents(G):
        alpha = 0.6726 / float(np.max(np.linalg.eigvalsh(nx.to_numpy_array(G))))
        return compute_karate_centralities(G, katz_alpha=alpha)

    tmp = fig_dir / "_role_row.png"
    # karate club, degree
    K = dt.unweighted_karate_graph()
    cK = cents(K)
    base = fig_dir / "case_karate_degree.png"
    role_row([(K, cK["degree"].to_dict(), True, "degree, top-first"),
              (K, cK["degree"].to_dict(), False, "degree, bottom-first")],
             Image.open(base).width, "g", tmp, height_in=3.6)
    append_row(base, tmp)
    # Florentine families, eigenvector and betweenness
    H, nm = ncd.load("florentine")
    cF = cents(H)
    base = fig_dir / "case_florence_hub_bridge.png"
    role_row([(H, cF[m].to_dict(), top, f"{m}, {'top' if top else 'bottom'}-first")
              for m in ("eigenvector", "betweenness") for top in (True, False)],
             Image.open(base).width, "e", tmp, height_in=3.6)
    append_row(base, tmp)
    # Les Miserables, PageRank across tau, top-first
    from case_studies import TAUS, pagerank_tau
    L, nmL = ncd.load("lesmis")
    base = fig_dir / "case_lesmis_pagerank.png"
    for top, letter in ((True, "f"), (False, "g")):
        role_row([(L, pagerank_tau(L, t).to_dict(), top, f"τ = {t:g}") for t in TAUS],
                 Image.open(base).width, letter, tmp, height_in=3.4 if top else 3.9, letters_each=False,
                 legend=not top, row_title=f"Roles as the PageRank filtration unfolds, {'top' if top else 'bottom'}-first")
        append_row(base, tmp)
    tmp.unlink()
    # print the counts used in the text
    for name, G, sc in (("karate degree", K, cK["degree"]), ("florence eigenvector", H, cF["eigenvector"]),
                        ("florence betweenness", H, cF["betweenness"])):
        for top in (True, False):
            df = role_counts(G, sc.to_dict(), top)
            print(f"{name:22s} {'top' if top else 'bottom'}-first final counts:", df.iloc[-1].to_dict())
    for t in TAUS:
        for top in (True, False):
            df = role_counts(L, pagerank_tau(L, t).to_dict(), top)
            print(f"lesmis tau={t:g} {'top' if top else 'bottom'} final:", df.iloc[-1].to_dict())


if __name__ == "__main__":
    main()
