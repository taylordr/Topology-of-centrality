import figstyle  # noqa: F401  (2x fonts, no suptitles)
import numpy as np, matplotlib.pyplot as plt, networkx as nx
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle
BLUE, BLUE_L, ORANGE, ORANGE_L = "#257de0", "#e7f1fb", "#f47230", "#fdeee6"
INK, INK2, EDGE, GHOST = "#191919", "#5c5c5c", "#8a8a8a", "#cfcfcf"
plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK})
fig = plt.figure(figsize=(16, 11.9)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 32); ax.set_ylim(0, 21.2); ax.axis("off")

def box(x, y, w, h, fc, ec, lw=1.2, r=0.35, z=1):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, zorder=z))

def draw_graph(G, pos, ox, oy, s=1.0, node_col=None, node_size=None, edge_col=None, edge_w=None):
    for u, v in G.edges():
        c = (edge_col or {}).get((u, v), (edge_col or {}).get((v, u), GHOST))
        w = (edge_w or {}).get((u, v), (edge_w or {}).get((v, u), 1.2))
        ax.plot([ox + s * pos[u][0], ox + s * pos[v][0]], [oy + s * pos[u][1], oy + s * pos[v][1]], color=c, lw=w, zorder=3, solid_capstyle="round")
    for n in G:
        c = (node_col or {}).get(n, "white"); r = (node_size or {}).get(n, 0.17)
        ax.add_patch(Circle((ox + s * pos[n][0], oy + s * pos[n][1]), r, fc=c, ec=EDGE if c == "white" else c, lw=1.2, zorder=4))

def arrow(p, q, col, lw=1.6, rad=0.0, ls="-", head=9, z=5):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>,head_length=0.7,head_width=0.4", mutation_scale=head * 1.4,
                                 color=col, lw=lw, connectionstyle=f"arc3,rad={rad}", linestyle=ls, zorder=z,
                                 shrinkA=2, shrinkB=6))

# ---- glyphs (each drawn in a ~3.2 x 2.4 box with origin ox, oy) ----
def g_degree(ox, oy, col):
    G = nx.star_graph(6); pos = {0: (1.5, 1.2)}
    for i in range(1, 7): a = 2 * np.pi * i / 6; pos[i] = (1.5 + 1.05 * np.cos(a), 1.2 + 0.95 * np.sin(a))
    draw_graph(G, pos, ox, oy, node_col={0: col}, node_size={0: 0.28}, edge_col={(0, i): col for i in range(1, 7)}, edge_w={(0, i): 2 for i in range(1, 7)})

def g_core(ox, oy, col):
    G = nx.complete_graph(4); G.add_edges_from([(0, 4), (1, 5), (5, 6), (2, 7), (3, 8)])
    pos = {0: (1.1, 1.6), 1: (1.9, 1.6), 2: (1.1, 0.8), 3: (1.9, 0.8), 4: (0.3, 2.1), 5: (2.7, 2.05), 6: (3.1, 1.2), 7: (0.25, 0.35), 8: (2.7, 0.3)}
    ec = {e: col for e in nx.complete_graph(4).edges()}
    draw_graph(G, pos, ox, oy, node_col={i: col for i in range(4)}, edge_col=ec, edge_w={e: 2 for e in ec})
    ax.add_patch(FancyBboxPatch((ox + 0.75, oy + 0.45), 1.5, 1.5, boxstyle="round,pad=0,rounding_size=0.35", fc="none", ec=col, lw=1, ls="--", zorder=2))

def g_geodesic(ox, oy, col):
    G = nx.Graph(); G.add_edges_from([(0, 1), (1, 2), (2, 3), (0, 4), (4, 5), (5, 3), (1, 6), (6, 2), (4, 7)])
    pos = {0: (0.2, 1.2), 1: (1.0, 1.9), 2: (2.1, 1.9), 3: (2.95, 1.2), 4: (1.0, 0.45), 5: (2.1, 0.45), 6: (1.55, 2.55), 7: (0.3, 0.1)}
    path = [(0, 1), (1, 2), (2, 3)]
    draw_graph(G, pos, ox, oy, node_col={0: INK2, 3: INK2, 1: col, 2: col}, node_size={1: 0.22, 2: 0.22}, edge_col={e: col for e in path}, edge_w={e: 2.4 for e in path})
    ax.text(ox + 0.2, oy + 1.55, "s", ha="center", fontsize=9, color=INK2); ax.text(ox + 2.95, oy + 1.55, "t", ha="center", fontsize=9, color=INK2)

def g_spread(ox, oy, col):
    G = nx.Graph(); G.add_edges_from([(0, 1), (0, 2), (0, 3), (1, 4), (1, 5), (2, 6), (3, 7), (3, 8)])
    pos = {0: (0.35, 1.2), 1: (1.4, 2.0), 2: (1.4, 1.2), 3: (1.4, 0.4), 4: (2.6, 2.35), 5: (2.6, 1.75), 6: (2.6, 1.2), 7: (2.6, 0.65), 8: (2.6, 0.05)}
    draw_graph(G, pos, ox, oy, node_col={0: col, 1: col, 2: col, 3: col}, node_size={0: 0.22})
    for u, v in G.edges():
        p, q = np.array(pos[u]), np.array(pos[v]); arrow((ox + p[0], oy + p[1]), (ox + q[0], oy + q[1]), col, lw=1.4, head=7)

def g_restart(ox, oy, col):
    G = nx.cycle_graph(5); G.add_edges_from([(0, 2), (5, 6), (6, 7)])
    pos = {0: (0.4, 1.6), 1: (1.1, 2.3), 2: (1.6, 1.4), 3: (1.0, 0.55), 4: (0.25, 0.75), 5: (2.4, 2.25), 6: (2.95, 1.45), 7: (2.7, 0.5)}
    G.add_edge(1, 5)
    draw_graph(G, pos, ox, oy, node_col={1: col}, node_size={1: 0.22})
    for a, b in [(4, 0), (0, 1), (1, 5)]:
        p, q = np.array(pos[a]), np.array(pos[b]); arrow((ox + p[0], oy + p[1]), (ox + q[0], oy + q[1]), col, lw=1.8, rad=0.25, head=7)
    p, q = np.array(pos[5]), np.array(pos[3]); arrow((ox + p[0], oy + p[1]), (ox + q[0], oy + q[1]), INK2, lw=1.3, rad=-0.45, ls=(0, (3, 2)), head=7)
    ax.text(ox + 1.9, oy - 0.25, "jump", fontsize=8.5, color=INK2, style="italic")

def g_closed(ox, oy, col):
    G = nx.Graph(); G.add_edges_from([(0, 1), (1, 2), (2, 0), (0, 3), (3, 1), (2, 4), (3, 5)])
    pos = {0: (0.7, 1.05), 1: (2.0, 1.05), 2: (1.35, 2.15), 3: (1.35, 0.1), 4: (2.75, 2.35), 5: (2.75, 0.05)}
    draw_graph(G, pos, ox, oy, node_col={0: col}, node_size={0: 0.24})
    for u, v in [(0, 2), (2, 1), (1, 0)]:
        p, q = np.array(pos[u]), np.array(pos[v]); arrow((ox + p[0], oy + p[1]), (ox + q[0], oy + q[1]), col, lw=1.9, rad=-0.3, head=7)

def g_current(ox, oy, col):
    G = nx.Graph(); G.add_edges_from([(0, 1), (1, 2), (2, 3), (0, 4), (4, 3), (0, 5), (5, 6), (6, 3), (4, 2)])
    pos = {0: (0.2, 1.2), 1: (1.1, 2.1), 2: (2.1, 2.1), 3: (3.0, 1.2), 4: (1.6, 1.2), 5: (1.1, 0.3), 6: (2.1, 0.3)}
    w = {(0, 4): 3.6, (4, 3): 3.0, (0, 1): 2.2, (1, 2): 2.2, (2, 3): 2.8, (4, 2): 0.9, (0, 5): 1.6, (5, 6): 1.6, (6, 3): 1.6}
    draw_graph(G, pos, ox, oy, node_col={0: INK2, 3: INK2, 4: col}, node_size={4: 0.24}, edge_col={e: col for e in w}, edge_w=w)
    ax.text(ox + 0.2, oy + 1.55, "s", ha="center", fontsize=9, color=INK2); ax.text(ox + 3.0, oy + 1.55, "t", ha="center", fontsize=9, color=INK2)

def g_removal(ox, oy, col):
    G = nx.Graph(); G.add_edges_from([(0, 1), (0, 2), (0, 3), (0, 4), (1, 2), (3, 4), (2, 5), (4, 6)])
    pos = {0: (1.55, 1.2), 1: (0.75, 2.05), 2: (0.45, 1.0), 3: (2.35, 2.05), 4: (2.6, 0.95), 5: (0.3, 0.1), 6: (2.95, 0.1)}
    for u, v in G.edges():
        on = 0 not in (u, v)
        ax.plot([ox + pos[u][0], ox + pos[v][0]], [oy + pos[u][1], oy + pos[v][1]], color=GHOST if on else col,
                lw=1.2 if on else 1.6, ls="-" if on else (0, (3, 2)), zorder=3)
    for n in G:
        if n == 0:
            ax.add_patch(Circle((ox + pos[n][0], oy + pos[n][1]), 0.32, fc="white", ec=col, lw=2.2, ls=(0, (2.5, 1.5)), zorder=4))
            ax.plot([ox + pos[n][0] - 0.17, ox + pos[n][0] + 0.17], [oy + pos[n][1] - 0.17, oy + pos[n][1] + 0.17], color=col, lw=2.6, zorder=5)
            ax.plot([ox + pos[n][0] - 0.17, ox + pos[n][0] + 0.17], [oy + pos[n][1] + 0.17, oy + pos[n][1] - 0.17], color=col, lw=2.6, zorder=5)
        else:
            ax.add_patch(Circle((ox + pos[n][0], oy + pos[n][1]), 0.17, fc="white", ec=EDGE, lw=1.2, zorder=4))
    ax.text(ox + 1.55, oy + 2.45, "\u03bb\u2081 drops", ha="center", fontsize=8.5, color=INK2, style="italic")

# ---- layout ----
COLS = [dict(x=0.4, col=BLUE, bg=BLUE_L, head="Structure-based", sub="Appendix A.1",
             cards=[("Local structure", "Degree", "How many neighbours\ndoes a node have?", g_degree),
                    ("Cohesive structure", "k-shell", "How deep in a mutually\nconnected core is it?", g_core),
                    ("Small subgraphs", "Subgraph centrality", "How many triangles and\nshort cycles is it on?", g_closed),
                    ("Geodesic structure", "Closeness \u00b7 Betweenness", "How near is it to everyone?\nHow often is it between?", g_geodesic)]),
        dict(x=16.2, col=ORANGE, bg=ORANGE_L, head="Dynamics-based", sub="Appendix A.2",
             cards=[("Cascades", "Eigenvector \u00b7 Katz", "Exposure to what is\ncopied along every walk", g_spread),
                    ("Walks with restart", "PageRank", "How often a walker visits\nif it sometimes jumps", g_restart),
                    ("Transport", "Current-flow betweenness", "Current through a node,\nover all s\u2013t routes", g_current),
                    ("Response to removal", "Dynamical importance", "How much does removing\nit change the dynamics?", g_removal)])]
W, top, ch, gap = 15.4, 21.2, 4.3, 0.3
for C in COLS:
    n = len(C["cards"]); colh = 1.5 + n * ch + (n - 1) * gap + 0.35
    C["bottom"] = top - colh
    box(C["x"], top - colh, W, colh, C["bg"], C["col"], lw=1.6, r=0.5, z=0)
    ax.text(C["x"] + 0.45, top - 0.75, C["head"], fontsize=15, fontweight="bold", color=INK, va="center")
    for i, (title, measures, q, glyph) in enumerate(C["cards"]):
        y = top - 1.5 - (i + 1) * ch - i * gap
        box(C["x"] + 0.3, y, W - 0.6, ch, "white", C["col"], lw=1.1, r=0.3, z=1)
        glyph(C["x"] + 0.55, y + (ch - 2.4) / 2, C["col"])
        tx = C["x"] + 4.25
        ax.text(tx, y + ch - 0.6, title, fontsize=11.5, fontweight="bold", va="center")
        ax.text(tx, y + ch - 1.4, measures, fontsize=11, color=C["col"], fontweight="bold", va="center")
        ax.text(tx, y + 1.05, q, fontsize=9.5, color=INK2, va="center", linespacing=1.25)
bottom = min(C["bottom"] for C in COLS)
ny0 = bottom
ax.set_ylim(ny0 - 0.3, 21.4); ax.set_xlim(0, 32)
fig.set_size_inches(16, 16 * (21.7 - ny0) / 32)
fig.savefig("figures/centrality_concept_map.png", dpi=200, facecolor="white")
