"""Role profiles against degree-preserving null models.

For each network of corpus_roles.py and each of degree, PageRank and
closeness, compare the role profile with those of degree-preserving rewirings
(double edge swaps, 2|E| swaps each, largest connected component).  Writes
corpus/null_profiles.csv with the observed fractions, the null mean and
standard deviation, and the difference observed - null.
"""
import sys
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

from corpus_roles import NETS, load
from node_roles import node_roles, ROLES

MEAS = {"degree": lambda G: dict(G.degree()),
        "pagerank": lambda G: nx.pagerank(G, alpha=0.85),
        "closeness": lambda G: nx.closeness_centrality(G)}


def prof(G, sc, top):
    r = node_roles(G, sc, top)
    return pd.Series([r[v][0] for v in G]).value_counts(normalize=True).reindex(ROLES, fill_value=0.0)


def main(data_dir, samples=5, out=Path("corpus")):
    rows = []
    rng = np.random.default_rng(1)
    for name, (rel, domain) in NETS.items():
        G = load(Path(data_dir) / rel)
        nulls = []
        for s in range(samples):
            H = G.copy()
            nx.double_edge_swap(H, nswap=2 * H.number_of_edges(), max_tries=20 * H.number_of_edges(),
                                seed=int(rng.integers(1 << 30)))
            H = H.subgraph(max(nx.connected_components(H), key=len)).copy()
            nulls.append(H)
        for meas, f in MEAS.items():
            if meas == "closeness" and G.number_of_nodes() > 2000:
                continue
            obs_sc = f(G)
            null_sc = [f(H) for H in nulls]
            for top in (True, False):
                o = prof(G, obs_sc, top)
                N = pd.DataFrame([prof(H, sc, top) for H, sc in zip(nulls, null_sc)])
                for r in ROLES:
                    rows.append(dict(network=name, domain=domain, measure=meas, direction="top" if top else "bottom",
                                     role=r, observed=o[r], null_mean=N[r].mean(), null_sd=N[r].std(ddof=1),
                                     diff=o[r] - N[r].mean()))
        print(name, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "null_profiles.csv", index=False)
    return df


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "../hazyresearch/hyperbolics/data/edges")
