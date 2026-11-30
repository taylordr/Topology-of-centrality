"""Centrality measures for Zachary's karate club network using NetworkX."""

import networkx as nx
import pandas as pd


def unweighted_karate_graph():
    """Zachary's karate club as an unweighted graph.

    ``nx.karate_club_graph()`` stores Zachary's interaction counts in an edge
    attribute named ``weight``, and some NetworkX functions (e.g. ``pagerank``)
    use it by default. This study treats the network as unweighted, so the
    edge attributes are dropped. Node attributes (the ``club`` label) are kept.
    """
    K = nx.karate_club_graph()
    G = nx.Graph()
    G.add_nodes_from(K.nodes(data=True))
    G.add_edges_from(K.edges())
    return G


def compute_karate_centralities(G=None, katz_alpha=0.1):
    """Compute common centrality measures for the karate club network.

    Parameters
    ----------
    G : networkx.Graph, optional
        Graph to analyze. Defaults to the unweighted karate club
        (``unweighted_karate_graph()``). All measures ignore edge weights.
    katz_alpha : float
        Katz attenuation; must be below 1 / lambda_1 of the adjacency matrix.
        The default 0.1 is 0.67 / lambda_1 for the karate club.

    Returns
    -------
    pandas.DataFrame
        One row per node, one column per centrality measure, plus the
        node's ``club`` faction label when available.
    """
    if G is None:
        G = unweighted_karate_graph()

    measures = {
        "degree": nx.degree_centrality(G),
        "betweenness": nx.betweenness_centrality(G, weight=None),
        "closeness": nx.closeness_centrality(G, distance=None),
        "eigenvector": nx.eigenvector_centrality(G, max_iter=1000, weight=None),
        "pagerank": nx.pagerank(G, alpha=0.85, weight=None),
        "katz": nx.katz_centrality_numpy(G, alpha=katz_alpha, weight=None),
        "kshell": nx.core_number(G),
        "subgraph": nx.subgraph_centrality(G),
        "current_flow_betweenness": nx.current_flow_betweenness_centrality(G, weight=None),
    }

    df = pd.DataFrame(measures)
    df.index.name = "node"
    clubs = nx.get_node_attributes(G, "club")
    if clubs:
        df.insert(0, "club", pd.Series(clubs))
    return df


if __name__ == "__main__":
    df = compute_karate_centralities()
    pd.set_option("display.width", 120)
    print(df.round(4).to_string())
    print("\nTop 5 nodes by each measure:")
    for col in df.columns.drop("club", errors="ignore"):
        print(f"  {col:12s} {df[col].nlargest(5).index.tolist()}")
