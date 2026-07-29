# Data Science Lab 12 & 13
# Network Analysis, Spectral Clustering, Kernighan-Lin Bisection, SimRank

import networkx as nx
import matplotlib.pyplot as plt
from sklearn.cluster import SpectralClustering
from networkx.algorithms.community import kernighan_lin_bisection


# ============================================================
# LAB 12
# Task 1: Basic Network Analysis
# ============================================================

G = nx.Graph()

edges = [
    (1, 2), (1, 3), (2, 3),
    (3, 4), (4, 5), (5, 6), (6, 4)
]

G.add_edges_from(edges)

print("Task 1: Basic Network Analysis")
print("Number of Nodes:", G.number_of_nodes())
print("Number of Edges:", G.number_of_edges())

degree_centrality = nx.degree_centrality(G)
print("\nDegree Centrality:")
for node, value in degree_centrality.items():
    print(f"Node {node}: {value:.4f}")

clustering_coefficient = nx.clustering(G)
print("\nClustering Coefficient:")
for node, value in clustering_coefficient.items():
    print(f"Node {node}: {value:.4f}")


# ============================================================
# Task 2: Spectral Clustering
# ============================================================

karate_graph = nx.karate_club_graph()

A = nx.to_numpy_array(karate_graph)

sc = SpectralClustering(
    n_clusters=2,
    affinity="precomputed",
    assign_labels="kmeans",
    random_state=42
)

labels = sc.fit_predict(A)

print("\nTask 2: Spectral Clustering")
print("Node - Cluster Assignment:")
for node, label in zip(karate_graph.nodes(), labels):
    print(f"Node {node}: Cluster {label}")


# ============================================================
# Task 3: Spectral Clustering Visualization
# ============================================================

colors = []

for label in labels:
    if label == 0:
        colors.append("red")
    else:
        colors.append("blue")

plt.figure(figsize=(9, 7))
pos = nx.spring_layout(karate_graph, seed=42)
nx.draw(
    karate_graph,
    pos,
    with_labels=True,
    node_color=colors,
    node_size=600,
    font_size=9,
    edge_color="gray"
)
plt.title("Task 3: Spectral Clustering Visualization")
plt.savefig("task3_spectral_clustering_visualization.png", dpi=300, bbox_inches="tight")
plt.show()


# ============================================================
# LAB 13
# Task 4: Kernighan-Lin Bisection
# ============================================================

G_kl = nx.karate_club_graph()

partition = kernighan_lin_bisection(G_kl, seed=42)

group1 = sorted(list(partition[0]))
group2 = sorted(list(partition[1]))

print("\nTask 4: Kernighan-Lin Bisection")
print("Partition 1:")
print(group1)

print("\nPartition 2:")
print(group2)


# ============================================================
# Task 5: SimRank Similarity
# ============================================================

G_sim = nx.Graph()
G_sim.add_edges_from(edges)

similarity = nx.simrank_similarity(G_sim)

print("\nTask 5: SimRank Similarity")
print("Similarity Matrix:")
for source in sorted(similarity.keys()):
    for target in sorted(similarity[source].keys()):
        print(f"SimRank({source}, {target}) = {similarity[source][target]:.4f}")
    print()


# ============================================================
# Task 6: Community Detection Using SimRank
# ============================================================

threshold = 0.6
communities = []
visited = set()

for node in sorted(G_sim.nodes()):
    if node in visited:
        continue

    community = [node]

    for other_node in sorted(G_sim.nodes()):
        if other_node != node and similarity[node][other_node] > threshold:
            community.append(other_node)

    for community_node in community:
        visited.add(community_node)

    communities.append(sorted(community))

print("\nTask 6: Community Detection Using SimRank")
print("Threshold:", threshold)
print("Detected Communities:")
for i, community in enumerate(communities, start=1):
    print(f"Community {i}: {community}")
