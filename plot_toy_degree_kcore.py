import figstyle  # noqa: F401  (2x fonts, no suptitles)
import networkx as nx, numpy as np, matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
G = nx.Graph()
G.add_edges_from([('a','b'),('a','c'),('a','d'),('b','c'),('b','d'),('c','d'),('e','a'),('e','b'),('e','c'),
                  ('d','f'),('f','g'),('g','h'),('h','d'),('g','i'),('i','j'),('i','k'),('i','l')])
deg = dict(G.degree()); core = nx.core_number(G)
pos = {'a':(0,1.0),'b':(-0.9,0.35),'c':(-0.1,0.0),'d':(0.75,0.45),'e':(-0.95,1.25),
       'f':(1.55,1.05),'g':(2.25,0.45),'h':(1.55,-0.15),'i':(3.15,0.45),
       'j':(3.75,1.15),'k':(3.95,0.45),'l':(3.75,-0.25)}
BLUE, ORANGE, INK, INK2, GHOST, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e3e3e3", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK})
K = [5, 4, 3, 2, 1]
from matplotlib.colors import LinearSegmentedColormap
CMAP = LinearSegmentedColormap.from_list("blue_seq", ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
fig = plt.figure(figsize=(20, 18))
gs = fig.add_gridspec(4, 5, height_ratios=[0.5, 1, 1, 1.0], hspace=0.42, wspace=0.06)

# (a) centrality-by-node heatmap, as in the karate club figure (rows = measures, columns = nodes)
order = sorted(G, key=lambda v: (-deg[v], -core[v], v))
rows = [("Degree", deg), ("Core number (k-shell)", core)]
axh = fig.add_subplot(gs[0, 1:4])
M = np.array([[f[v] for v in order] for _, f in rows], float)
Ms = (M - M.min(1, keepdims=True)) / (M.max(1, keepdims=True) - M.min(1, keepdims=True))
axh.imshow(Ms, cmap=CMAP, aspect="auto", vmin=0, vmax=1)
for r in range(M.shape[0]):
    for c in range(M.shape[1]):
        axh.text(c, r, f"{int(M[r, c])}", ha="center", va="center", fontsize=10, fontweight="bold",
                 color="white" if Ms[r, c] > 0.55 else INK)
axh.set_xticks(range(len(order)), order, fontsize=11, style="italic")
axh.set_yticks(range(len(rows)), [n for n, _ in rows], fontsize=11)
axh.set_xticks([x - 0.5 for x in range(1, len(order))], minor=True)
axh.set_yticks([0.5], minor=True)
axh.grid(which="minor", color="white", linewidth=2); axh.tick_params(which="both", length=0)
for sp in axh.spines.values(): sp.set_visible(False)
axh.set_xlabel("Node (sorted by degree)", color=INK2)
axh.set_title("(a) Degree and core number by node", loc="left", fontsize=12.5)

def betti(S):
    H = G.subgraph(S)
    if len(H) == 0: return 0, 0
    c = nx.number_connected_components(H); return c, H.number_of_edges() - len(H) + c

def panel(ax, S, label_fn, extra=set()):
    for u, v in G.edges():
        on = u in S and v in S
        ax.plot([pos[u][0], pos[v][0]], [pos[u][1], pos[v][1]], color="#7a7a7a" if on else GHOST,
                lw=1.6 if on else 1, zorder=1)
    for v in G:
        on = v in S
        col = ORANGE if v in extra else (BLUE if on else "white")
        ax.scatter(*pos[v], s=700, color=col, edgecolors=(col if on else "#c8c8c8"), linewidths=1.5, zorder=2)
        ax.text(*pos[v], label_fn(v), ha="center", va="center", fontsize=8.5, fontweight="bold",
                color="white" if on else "#b0b0b0", zorder=3)
        ax.text(pos[v][0] + 0.26, pos[v][1] + 0.3, v, fontsize=7.5, color=INK2, style="italic", zorder=3)
    b0, b1 = betti(S)
    ax.text(0.02, -0.04, f"β₀ = {b0}, β₁ = {b1}", transform=ax.transAxes, fontsize=10, color=INK, va="top")
    ax.set_xlim(-1.5, 4.5); ax.set_ylim(-0.8, 1.8); ax.set_aspect("equal"); ax.axis("off")

for j, k in enumerate(K):
    S = {v for v in G if deg[v] >= k}; C = {v for v in G if core[v] >= k}
    ax = fig.add_subplot(gs[1, j]); panel(ax, S, lambda v: str(deg[v]), extra=S - C)
    ax.set_title(("(b) " if j == 0 else "") + f"degree ≥ {k}", loc="left", fontsize=12)
    if j == 0: ytop1 = ax.get_position().y1
    ax = fig.add_subplot(gs[2, j]); panel(ax, C, lambda v: str(core[v]))
    ax.set_title(("(c) " if j == 0 else "") + f"{k}-core" + (" (empty)" if not C else ""), loc="left", fontsize=12)
    if j == 0: ytop2 = ax.get_position().y1

# barcodes
def bars(f):
    # superlevel persistence on the graph, via union-find over decreasing thresholds
    import gudhi
    st = gudhi.SimplexTree()
    for v in G: st.insert([ord(v)], filtration=-f[v])
    for u, v in G.edges(): st.insert([ord(u), ord(v)], filtration=max(-f[u], -f[v]))
    st.compute_persistence(persistence_dim_max=True)
    out = []
    for dim in (0, 1):
        for b, d in st.persistence_intervals_in_dimension(dim):
            out.append((dim, -b, -d if np.isfinite(d) else 0.4))
    return sorted(out, key=lambda x: (x[0], -x[1], x[2]))

def barcode(ax, f, title, note):
    B = bars(f)
    for i, (dim, b, d) in enumerate(B):
        col = BLUE if dim == 0 else "#7a7a7a"
        ax.plot([b, d], [i, i], color=col, lw=4, solid_capstyle="butt")
        if d == 0.4:
            ax.annotate("", xy=(0.25, i), xytext=(0.4, i), arrowprops=dict(arrowstyle="->", color=col, lw=1.3))
    ax.set_xlim(5.4, 0.2); ax.set_ylim(len(B) - 0.4, -0.8)
    ax.set_xticks([5, 4, 3, 2, 1]); ax.set_yticks([])
    ax.set_xlabel("threshold k (decreasing →)", color=INK2)
    for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID); ax.tick_params(length=0, colors=INK2)
    ax.grid(axis="x", color=GRID); ax.set_axisbelow(True)
    ax.set_title(title, loc="left", fontsize=12)
    n0 = sum(1 for x in B if x[0] == 0)
    ax.text(5.35, n0 / 2 - 0.5, "H₀", color=BLUE, fontsize=11, va="center")
    ax.text(5.35, n0 + (len(B) - n0) / 2 - 0.5, "H₁", color="#7a7a7a", fontsize=11, va="center")
    return B

g3 = gs[3, :].subgridspec(1, 2, wspace=0.15)
axd = fig.add_subplot(g3[0]); axc = fig.add_subplot(g3[1])
Bd = barcode(axd, deg, "(d) Degree filtration",
             "Hub i starts its own H₀ bar at k = 4 and only joins d's component at k = 2.\nThe core's cycles are born at k = 4, when a, b, c, d enter.")
Bc = barcode(axc, core, "(e) k-core filtration",
             "One H₀ bar: no spurious second center.\nThe same six cycles, born at k = 3 (core) and k = 2 (ring).")
fig.suptitle("Toy example: the degree superlevel filtration and the k-core filtration", x=0.075, ha="left", fontsize=16, y=0.955)
fig.savefig('figures/toy_degree_kcore.png', dpi=200, facecolor="white", bbox_inches="tight")
print(Bd); print(Bc)
