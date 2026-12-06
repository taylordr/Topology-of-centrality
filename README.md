# Topology of Importance in Networks

Code for the paper *Topology of Importance in Networks* (D. Taylor). Each
centrality measure defines a superlevel filtration of the graph: nodes enter
in order of importance, and persistent homology records how the important
nodes connect (H0, components) and close loops (H1, cycles). Bottleneck
distances between persistence diagrams compare measures by the *shape* of
importance rather than by node-by-node rank agreement.

All measures ignore edge weights.


## Interactive filtration explorer

**[taylordr.github.io/Topology-of-centrality](https://taylordr.github.io/Topology-of-centrality/)**:
watch a centrality filtration build a small network node by node, with the barcode
and persistence diagram updating alongside. Pick the network (running example, barbell,
ring of cliques, Krackhardt kite, Florentine families, karate club, Les Misérables), any
of the nine centralities, raw / max-normalized / rank values, and superlevel or sublevel
direction. Nodes are coloured by their topological role (initiator, extender, closer, merger,
merger + closer; see `node_roles.py`), hovering a node shows its k, m and Betti-number update,
and a third panel counts the roles as the filtration unfolds. The page is a single file, `docs/index.html`, served by GitHub Pages.

## Install

```bash
pip install -r requirements.txt
```

Requires Python 3.9+ with `networkx`, `numpy`, `pandas`, `scipy`,
`matplotlib`, `gudhi` and (for the zigzag filtrations) `dionysus`.

## Scripts

Every script writes its figures to `figures/` and prints the numbers quoted
in the paper.

| Script | What it does | Figures (paper numbering) |
|---|---|---|
| `running_example.py` | The running example (12-node graph): top-five sets under three measures; value vs rank normalization | Fig 4 |
| `plot_concept_map.py` | Concept map of the centrality measures of Section 2.2 | Fig 2 |
| `toy_compare_tda.py` | All nine measures on the running example: heatmap, barcodes, bottleneck matrices | Figs 3, S15, S16 |
| `tutorial_tda.py` | TDA tutorial on the running example with integer degree values: values, simplex tree, snapshots with H0/H1 generators, barcode and persistence diagram | Fig 1 |
| `direction_tda.py` | Top-first (superlevel) vs bottom-first (sublevel) filtrations | Figs S26, S28 |
| `toy_features.py` | What H0 and H1 mean for hub-type (degree) and bridge-type (betweenness) measures on three toy graphs; writes the top-first figure and the bottom-first figure (`toy_features_bottom.png`) | Figs 5, S27 |
| `node_roles.py` | Topological node roles (initiator, extender, closer, merger, merger + closer) from how each node changes β0 and β1 when it enters; schematic and running example, and role-by-rank tables over seven networks | Fig 6 |
| `role_panels.py` | Role-count panels (roles as each filtration unfolds), appended to the case-study figures; run after `case_studies.py` | Figs 7–9 (bottom rows) |
| `corpus_roles.py`, `corpus_nulls.py`, `corpus_figure.py` | Role profiles of 18 networks from four domains (social, information, biological, technological), compared with degree-preserving rewirings; data: edge lists in `data/edges` of https://github.com/HazyResearch/hyperbolics (pass that folder as the argument) | Fig 11 |
| `corpus_findings.py` | Six findings from the role profiles (closers vs mean degree; extenders by domain; technological networks; social networks vs null; collaboration and biological networks vs null; dendrogram of measures); run after `corpus_nulls.py` | Fig 12 |
| `case_studies.py` | Section 4 case studies: degree on the karate club, eigenvector vs betweenness on the Florentine families, PageRank across teleportation τ on Les Misérables | Figs 7, 8, 9 |
| `betweenness_sampling_tda.py` | Sampled betweenness (pair sampling) on a random geometric graph: ensemble diagrams vs exact, and speed-up | Fig 10 |
| `active_filtration_tda.py` | Active filtrations: the k-core as the active degree filtration; peeling and f* (generalized core) filtrations of all nine measures on four networks | Figs 13, S29–S37 |
| `case_active_karate.py` | Static vs f* vs peeling filtrations of degree and Katz on the karate club | Fig 14 |
| `zigzag_tda.py` | Zigzag filtration between two measures' top-k sets (Dionysus): degree vs betweenness on the running example, eigenvector vs betweenness on Florence | Figs 15, 16 |
| `toy_bifiltration_fig.py` | PageRank bifiltration X(t, τ) of the running example on the tight scale | Fig 17 |
| `case_lesmis_bifiltration.py` | PageRank bifiltrations of Les Misérables across τ: Hilbert function, joint thresholds, consensus | Fig 18 |
| `karate_centrality.py` | Nine node centralities for any graph; defaults to the unweighted karate club | — |
| `plot_centrality.py` | Karate club drawn once per measure; measures × nodes heatmap | Figs S1, S2 |
| `tda_centrality.py` | Eigenvector-centrality filtration of the karate club | Fig S3 |
| `compare_centralities_tda.py` | Nine measures on the karate club: barcodes, β1 vs top-k, bottleneck matrices | Figs S4, S5 |
| `param_family_tda.py` | PageRank (damping α = 1 − τ) and Katz (αλ1) at six parameter values each | Figs S6–S13 |
| `plot_toy_degree_kcore.py` | Degree superlevel filtration vs k-core filtration on the running example | Fig S14 |
| `network_compare_tda.py` | Nine measures on Krackhardt's kite, the Florentine families and Les Misérables, or on any downloaded network | Figs S17–S25 |
| `multiparam_tda.py` | Bifiltrations of the Katz and PageRank families on four networks: parameter axis (resolvent scores, tight scale), joint thresholds, consensus, four findings | Figs S38–S44 |

Figures 1–17 are in the main paper; Figures S1–S44 are in the Supplementary Material (proposed experiments in Section S1, supplementary results in Section S2).

Run everything:

```bash
python running_example.py
python plot_concept_map.py
python toy_compare_tda.py
python tutorial_tda.py
python direction_tda.py
python toy_features.py
python case_studies.py
python betweenness_sampling_tda.py   # several minutes (exact betweenness on n = 1487)
python active_filtration_tda.py
python case_active_karate.py
python zigzag_tda.py                 # needs dionysus
python toy_bifiltration_fig.py
python case_lesmis_bifiltration.py
python plot_centrality.py
python tda_centrality.py
python compare_centralities_tda.py
python param_family_tda.py            # or: python param_family_tda.py katz
python plot_toy_degree_kcore.py
python network_compare_tda.py         # kite, florentine, lesmis
python multiparam_tda.py
```

## Figure style

`figstyle.py` is imported by every plotting script. It doubles every font size
(including sizes passed as `fontsize=`), leaves out figure-level titles (the
paper's captions carry them), and saves with a tight bounding box. Change
`FONT_SCALE` there to rescale all text at once.

`replot_sampling.py` redraws Figure 10 from `figures/betweenness_sampling.pkl`
without rerunning the exact betweenness computation.

## Running on other networks

`network_compare_tda.py` accepts a GML, GraphML or edge-list file. Direction,
multi-edges, self-loops and weights are dropped, and the largest connected
component is kept (current-flow betweenness needs a connected graph). Katz
centrality uses α = 0.67/λ1, the same relative attenuation as α = 0.1 on the
karate club.

```bash
python network_compare_tda.py --file data/polblogs.gml   --name polblogs   --title "Political blogs"
python network_compare_tda.py --file data/netscience.gml --name netscience --title "Network science co-authorship"
```

See `data/README.md` for where to download these networks. For networks with
more than a few thousand cycles, the bottleneck distances take a few minutes.

## Conventions

* **Value normalization:** c / max c. Keeps gaps between scores.
* **Rank normalization:** node v enters at k(v)/n, where k(v) is the number of
  nodes at least as central as v, so tied nodes enter together. Invariant to
  any increasing transformation of the scores.
* The complex is the graph itself (no clique filling), so every H1 class is a
  cycle of the graph and never dies.
* The junction node of an H0 bar is the lower-valued endpoint of the edge that
  merges it into an older component.
