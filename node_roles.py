"""Topological node roles in a centrality filtration.

When node v enters a node filtration of a graph, let k be the number of
components of the subgraph already present that contain a neighbor of v, and
m the number of edges from v to that subgraph. Then

    beta_0 -> beta_0 + 1 - k,     beta_1 -> beta_1 + m - k,

so (k, m) sorts every node into exactly one role:

    initiator      k = 0           starts a component
    extender       k = 1, m = 1    grows one component
    closer         k = 1, m >= 2   closes m - 1 independent cycles
    merger         k >= 2, m = k   joins k components into one
    merger+closer  k >= 2, m > k   joins k components and closes m - k cycles

Running this file
* draws figures/node_roles.png: five schematic entries (top row) and the roles
  on the running example under degree and betweenness, top-first and
  bottom-first (bottom row);
* prints the roles on the running example and the role-by-rank tables over the
  seven small networks of the interactive explorer (docs/index.html), grouped
  into hub-type and bridge-type measures (closeness counts as bridge-type).

Ties are broken by node index (alphabetically on the running example).
"""
import json
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

import figstyle  # noqa: F401  (font scaling, tight bbox)
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from karate_centrality import compute_karate_centralities
from toy_compare_tda import NAMES, toy_graph

ROLES = ["initiator", "extender", "closer", "merger", "merger+closer"]
COLOR = {"initiator": "#257de0", "extender": "#9dc8f7", "closer": "#3d444d",
         "merger": "#f47230", "merger+closer": "#f47230"}
LABEL = {"initiator": "initiator", "extender": "extender", "closer": "closer",
         "merger": "merger", "merger+closer": "merger + closer"}
GROUP = {m: "hub" for m in ["degree", "kshell", "subgraph", "eigenvector", "katz", "pagerank"]}
GROUP.update({"closeness": "bridge", "betweenness": "bridge", "current_flow_betweenness": "bridge"})


def role_of(k, m):
    if k == 0:
        return "initiator"
    if k == 1:
        return "extender" if m == 1 else "closer"
    return "merger" if m == k else "merger+closer"


def node_roles(G, score, top_first=True):
    """Role, k and m of every node of G in the filtration by ``score``."""
    order = sorted(G, key=lambda v: ((-score[v]) if top_first else score[v], v))
    pos = {v: i for i, v in enumerate(order)}
    parent = {}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    out = {}
    for v in order:
        earlier = [u for u in G[v] if pos[u] < pos[v]]
        comps = {find(u) for u in earlier}
        k, m = len(comps), len(earlier)
        parent[v] = v
        for r in comps:
            parent[r] = v
        out[v] = (role_of(k, m), k, m)
    return out


# ---------------------------------------------------------------- schematic
SCHEMES = [
    # title, components (node coords, edges), new node, its edges, dashed stubs
    ("initiator", {"A": ([(0, 0), (1, 0), (0.5, 0.85)], [(0, 1), (1, 2), (0, 2)]),
                   "B": ([(2.3, -0.2), (3.1, 0.3)], [(0, 1)])},
     (2.6, 1.6), [], [(1.7, 2.2), (3.4, 1.9)]),
    ("extender", {"A": ([(0, 0), (1, 0), (0.5, 0.85)], [(0, 1), (1, 2), (0, 2)]),
                  "B": ([(2.3, -0.2), (3.1, 0.3)], [(0, 1)])},
     (1.6, 1.6), [("A", 2)], [(2.5, 2.2)]),
    ("closer", {"A": ([(0, 0), (1, -0.25), (2, -0.25), (3, 0)], [(0, 1), (1, 2), (2, 3)])},
     (1.5, 1.4), [("A", 0), ("A", 2), ("A", 3)], []),
    ("merger", {"A": ([(0, 0), (1, 0), (0.5, 0.85)], [(0, 1), (1, 2), (0, 2)]),
                "B": ([(2.3, -0.2), (3.1, 0.3)], [(0, 1)])},
     (1.7, 1.5), [("A", 2), ("B", 0)], []),
    ("merger+closer", {"A": ([(0, 0), (1, 0), (0.5, 0.85)], [(0, 1), (1, 2), (0, 2)]),
                       "B": ([(2.3, -0.2), (3.1, 0.3)], [(0, 1)]),
                       "C": ([(3.0, 1.9)], [])},
     (1.7, 1.6), [("A", 2), ("A", 1), ("B", 0), ("C", 0)], []),
]


def draw_scheme(ax, role, comps, v, vedges, stubs):
    for cid, (pts, es) in comps.items():
        for a, b in es:
            ax.plot(*zip(pts[a], pts[b]), color="#9aa4b0", lw=2.2, zorder=1)
        ax.scatter(*zip(*pts), s=170, color="#d5dae0", edgecolor="#6e7681", lw=1.2, zorder=2)
    for x, y in stubs:
        ax.plot([v[0], x], [v[1], y], color="#9aa4b0", lw=1.4, ls=(0, (3, 3)), zorder=1)
        ax.scatter([x], [y], s=110, facecolor="white", edgecolor="#9aa4b0", lw=1.2, ls="--", zorder=2)
    for cid, i in vedges:
        ax.plot(*zip(v, comps[cid][0][i]), color="#0b0b10", lw=3.0, zorder=1)
    ec = "#3d444d" if role == "merger+closer" else "#0b0b10"
    ax.scatter([v[0]], [v[1]], s=420, color=COLOR[role], edgecolor=ec,
               lw=3.5 if role == "merger+closer" else 1.5, zorder=3)
    ax.text(v[0], v[1], "v", ha="center", va="center", fontsize=7.5,
            color="white" if role != "extender" else "#0b0b10", zorder=4, fontweight="bold")
    k = len({c for c, _ in vedges})
    m = len(vedges)
    d0, d1 = 1 - k, m - k
    sgn = lambda d: "" if d == 0 else (f" + {d}" if d > 0 else f" \u2212 {-d}")
    ax.set_title(f"{LABEL[role]}\n$k = {k}$, $m = {m}$", fontsize=8.5)
    ax.text(0.5, -0.06, f"$\\beta_0 \\mapsto \\beta_0{sgn(d0)}$\n$\\beta_1 \\mapsto \\beta_1{sgn(d1)}$",
            transform=ax.transAxes, ha="center", va="top", fontsize=8)
    ax.set_xlim(-0.5, 3.6)
    ax.set_ylim(-0.7, 2.5)
    ax.set_aspect("equal")
    ax.axis("off")


# ---------------------------------------------------------------- running example
def draw_example(ax, G, pos, roles, title):
    nx.draw_networkx_edges(G, pos, ax=ax, edge_color="#9aa4b0", width=1.6)
    for v in G:
        r = roles[v][0]
        ax.scatter(*pos[v], s=460, color=COLOR[r], zorder=3,
                   edgecolor="#3d444d" if r == "merger+closer" else "white",
                   lw=3.5 if r == "merger+closer" else 1.5)
        ax.text(*pos[v], NAMES[v], ha="center", va="center", fontsize=7.5, zorder=4,
                color="#0b0b10" if r == "extender" else "white", fontweight="bold")
    ax.set_title(title, fontsize=8.5)
    ax.axis("off")


def main(out=Path("figures")):
    out.mkdir(exist_ok=True)
    G = toy_graph()
    alpha = 0.6726 / float(np.max(np.linalg.eigvalsh(nx.to_numpy_array(G))))
    df = compute_karate_centralities(G, katz_alpha=alpha)
    pos = nx.kamada_kawai_layout(G)

    fig = plt.figure(figsize=(16, 12.2))
    gs = fig.add_gridspec(3, 20, height_ratios=[1, 1.25, 0.72], hspace=0.45, wspace=0.2)
    letters = "abcdefghijklm"
    for i, sch in enumerate(SCHEMES):
        ax = fig.add_subplot(gs[0, 4 * i:4 * i + 4])
        draw_scheme(ax, *sch)
        ax.text(-0.02, 1.32, f"({letters[i]})", transform=ax.transAxes, fontsize=8.5, fontweight="bold")
    rows = []
    for j, (meas, top) in enumerate([("degree", True), ("degree", False),
                                     ("betweenness", True), ("betweenness", False)]):
        roles = node_roles(G, df[meas].to_dict(), top)
        ax = fig.add_subplot(gs[1, 5 * j:5 * j + 5])
        draw_example(ax, G, pos, roles, f"{meas}, {'top-first' if top else 'bottom-first'}")
        ax.text(-0.04, 1.13, f"({letters[5 + j]})", transform=ax.transAxes, fontsize=8.5, fontweight="bold")
        from role_panels import role_count_panel
        axr = fig.add_subplot(gs[2, 5 * j + 1:5 * j + 5])
        role_count_panel(axr, G, df[meas].to_dict(), top, f"({letters[9 + j]}) roles as it unfolds",
                         ylabel=(j == 0))
        rows.append({"filtration": f"{meas} {'top' if top else 'bottom'}-first",
                     **{r: " ".join(NAMES[v] for v in G if roles[v][0] == r) for r in ROLES}})
    handles = [Line2D([], [], ls="", marker="o", ms=13, mfc=COLOR[r],
                      mec="#3d444d" if r == "merger+closer" else "white", mew=3 if r == "merger+closer" else 1,
                      label=LABEL[r]) for r in ROLES]
    handles.append(Line2D([], [], ls="", marker="o", ms=11, mfc="#d5dae0", mec="#6e7681", label="already present"))
    handles[4] = Line2D([], [], ls="", marker="o", ms=13, mfc=COLOR["merger+closer"], mec="#3d444d", mew=3,
                        label="merger + closer (hatched in j–m)")
    fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False, fontsize=8,
               bbox_to_anchor=(0.5, -0.02))
    fig.savefig(out / "node_roles.png", dpi=200)
    plt.close(fig)
    pd.set_option("display.width", 200)
    print(pd.DataFrame(rows).to_string(index=False))


def role_tables(nets_json="docs/index.html"):
    """Role by rank third over the explorer's networks, by measure group and direction."""
    txt = Path(nets_json).read_text()
    start = txt.index("const NETS = ") + len("const NETS = ")
    nets = json.JSONDecoder().raw_decode(txt[start:])[0]
    rows = []
    for N in nets:
        n = len(N["labels"])
        G = nx.Graph()
        G.add_nodes_from(range(n))
        G.add_edges_from(map(tuple, N["edges"]))
        for meas, c in N["c"].items():
            c = np.asarray(c, float)
            q = (pd.Series(-c).rank(method="average").values - 1) / (n - 1)
            tier = np.where(q < 1 / 3, "top", np.where(q < 2 / 3, "middle", "bottom"))
            for top in (True, False):
                roles = node_roles(G, dict(enumerate(c)), top)
                rows += [dict(net=N["key"], meas=meas, group=GROUP[meas], top_first=top,
                              tier=tier[v], role=roles[v][0]) for v in G]
    df = pd.DataFrame(rows)
    for top in (True, False):
        for g in ("hub", "bridge"):
            s = df[(df.top_first == top) & (df.group == g)]
            t = (s.groupby(["net", "meas", "tier"]).role.value_counts(normalize=True).unstack(fill_value=0)
                 .groupby("tier").mean().reindex(index=["top", "middle", "bottom"], columns=ROLES).fillna(0))
            cnt = s.groupby(["net", "meas"]).role.value_counts().unstack(fill_value=0).reindex(columns=ROLES, fill_value=0)
            print(f"\n{'top' if top else 'bottom'}-first, {g}-type: % of each rank third (networks weighted equally)")
            print((100 * t).round(0).astype(int).to_string())
            print("mean count per filtration:", cnt.mean().round(1).to_dict())
    return df


if __name__ == "__main__":
    main()
    if Path("docs/index.html").exists():
        role_tables()
