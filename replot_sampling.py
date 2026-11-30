import pickle, numpy as np, networkx as nx
from pathlib import Path
from betweenness_sampling_tda import plot
n=1500
G = nx.random_geometric_graph(n, radius=np.sqrt(8 / (np.pi * n)), seed=1)
G = nx.Graph(G.subgraph(max(nx.connected_components(G), key=len)))
G = nx.convert_node_labels_to_integers(G, label_attribute="old")
label = f"a random geometric graph (n = {G.number_of_nodes()}, m = {G.number_of_edges()})"
t_exact, res, exact = pickle.load(open("figures/betweenness_sampling.pkl","rb"))
plot(G, label, t_exact, res, Path("figures") / "betweenness_sampling.png", exact)
