"""Role profiles across a corpus of networks from several domains.

For every network (largest connected component, unweighted, undirected) and
every centrality measure, the top-first and bottom-first filtrations sort the
nodes into the five topological roles of node_roles.py.  The *role profile*
of a (network, measure, direction) is the fraction of nodes in each role.

Data: edge lists from https://github.com/HazyResearch/hyperbolics
(data/edges), which mirrors standard network collections (Newman, Alon,
SNAP, Network Repository).  Pass the folder as the first argument.

Writes corpus/centralities_<net>.csv (cache) and corpus/role_profiles.csv.
"""
import sys
import time
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

from node_roles import node_roles, ROLES

NETS = {  # name: (relative path, domain)
    "karate": ("network datasets/karate.gml.edges", "social"),
    "dolphins": ("network datasets/dolphins.gml.edges", "social"),
    "prison": ("network datasets/prisoninter_st.txt.edges", "social"),
    "leaders": ("network datasets/leader2inter_st.txt.edges", "social"),
    "lesmis": ("network datasets/lesmis.gml.edges", "social"),
    "jazz": ("network datasets/jazz.edges", "social"),
    "netscience": ("network datasets/netscience.gml.edges", "social"),
    "ca_grqc": ("grqc.edges", "social"),
    "facebook": ("facebook_combined.edges", "social"),
    "celegans_neural": ("network datasets/celegansneural.gml.edges", "biological"),
    "diseasome": ("bio-diseasome.edges", "biological"),
    "yeast_ppi": ("bio-yeast.edges", "biological"),
    "power_grid": ("network datasets/power.gml.edges", "technological"),
    "s838_circuit": ("network datasets/s838_st.txt.edges", "technological"),
    "polbooks": ("network datasets/polbooks.gml.edges", "information"),
    "adjnoun": ("network datasets/adjnoun.gml.edges", "information"),
    "polblogs": ("network datasets/polblogs.gml.edges", "information"),
    "web_edu": ("web-edu.edges", "information"),
}
MEASURES = ["degree", "kshell", "subgraph", "eigenvector", "katz", "pagerank",
            "closeness", "betweenness", "current_flow_betweenness"]
GROUP = {m: "hub" for m in MEASURES[:6]}
GROUP.update({m: "bridge" for m in MEASURES[6:]})


def load(path):
    G = nx.Graph()
    for ln in open(path):
        p = ln.split()
        if len(p) >= 2 and p[0] != p[1]:
            G.add_edge(p[0], p[1])
    G = G.subgraph(max(nx.connected_components(G), key=len)).copy()
    return nx.convert_node_labels_to_integers(G)


def centralities(G):
    lam = float(np.max(np.linalg.eigvalsh(nx.to_numpy_array(G))))
    n = G.number_of_nodes()
    c = {
        "degree": dict(G.degree()),
        "kshell": nx.core_number(G),
        "subgraph": nx.subgraph_centrality(G),
        "eigenvector": nx.eigenvector_centrality_numpy(G),
        "katz": nx.katz_centrality_numpy(G, alpha=0.6726 / lam),
        "pagerank": nx.pagerank(G, alpha=0.85),
        "closeness": nx.closeness_centrality(G),
        "betweenness": nx.betweenness_centrality(G, normalized=False) if n <= 3000
        else nx.betweenness_centrality(G, k=1000, normalized=False, seed=0),
    }
    c["current_flow_betweenness"] = (nx.current_flow_betweenness_centrality(G) if n <= 1500
                                     else nx.approximate_current_flow_betweenness_centrality(G, epsilon=0.5, seed=0))
    return pd.DataFrame(c)


def profile(G, score, top_first):
    r = node_roles(G, score, top_first)
    roles = pd.Series([r[v][0] for v in G])
    return roles.value_counts(normalize=True).reindex(ROLES, fill_value=0.0)


def main(data_dir, out=Path("corpus")):
    out.mkdir(exist_ok=True)
    rows = []
    for name, (rel, domain) in NETS.items():
        G = load(Path(data_dir) / rel)
        cache = out / f"centralities_{name}.csv"
        t = time.time()
        if cache.exists():
            C = pd.read_csv(cache, index_col=0)
        else:
            C = centralities(G)
            C.to_csv(cache)
        n, m = G.number_of_nodes(), G.number_of_edges()
        for meas in MEASURES:
            sc = C[meas].to_dict()
            for top in (True, False):
                p = profile(G, sc, top)
                rows.append(dict(network=name, domain=domain, n=n, m=m, mean_degree=2 * m / n,
                                 measure=meas, group=GROUP[meas], direction="top" if top else "bottom", **p))
        print(f"{name:16s} {domain:13s} n={n:5d} m={m:6d}  {time.time() - t:6.1f}s", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "role_profiles.csv", index=False)
    return df


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "../hazyresearch/hyperbolics/data/edges")
