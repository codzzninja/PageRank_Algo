# pagerank_sequential.py
import numpy as np
import time

# ---------------------------
# Parameters
# ---------------------------
DAMPING = 0.85
MAX_ITER = 100
TOL = 1e-6
import os
import pickle
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GRAPH_FILE = os.path.join(BASE_DIR, 'data', 'graph.txt')
METADATA_FILE = os.path.join(BASE_DIR, 'data', 'doc_metadata.pkl')

# ---------------------------
# Step 1: Read the graph
# ---------------------------
print("Loading graph...")
edges = []
nodes_set = set()
with open(GRAPH_FILE) as f:
    for line in f:
        u, v = map(int, line.strip().split())
        edges.append((u, v))
        nodes_set.update([u, v])

N = max(nodes_set) + 1
print(f"Number of nodes: {N}")
print(f"Number of edges: {len(edges)}")

# Build adjacency list
in_edges = [[] for _ in range(N)]
out_degree = np.zeros(N, dtype=np.int32)

for u, v in edges:
    in_edges[v].append(u)
    out_degree[u] += 1

# ---------------------------
# Step 2: Initialize PageRank
# ---------------------------
pr = np.ones(N, dtype=np.float32) / N
pr_new = np.zeros(N, dtype=np.float32)

# ---------------------------
# Step 3: Power Iteration
# ---------------------------
print("Starting PageRank iterations...")
start_time = time.time()

for iteration in range(MAX_ITER):
    pr_new.fill((1.0 - DAMPING) / N)  # teleportation

    # PageRank update
    for v in range(N):
        for u in in_edges[v]:
            if out_degree[u] > 0:
                pr_new[v] += DAMPING * pr[u] / out_degree[u]

    # Check convergence
    diff = np.linalg.norm(pr_new - pr, 1)
    pr[:] = pr_new[:]

    print(f"Iteration {iteration+1}, diff = {diff:.6e}")
    if diff < TOL:
        print("Converged.")
        break

end_time = time.time()
print(f"Total execution time: {end_time - start_time:.2f} seconds")

# ---------------------------
# Step 4: Output top nodes
# ---------------------------
# Load metadata for display
metadata = {}
if os.path.exists(METADATA_FILE):
    with open(METADATA_FILE, 'rb') as f:
        metadata = pickle.load(f)

top_nodes = np.argsort(-pr)[:10]
print("\nTop 10 Pages by PageRank:")
for i, node in enumerate(top_nodes, 1):
    meta = metadata.get(node, {})
    title = meta.get('title', 'Unknown Title')
    url = meta.get('url', 'Unknown URL')
    print(f"{i}. Node {node}: {pr[node]:.8f}")
    print(f"   Title: {title}")
    print(f"   URL:   {url}")
    print("-" * 30)

# ---------------------------
# Step 5: Save PageRank scores
# ---------------------------
import os
output_path = os.path.join(os.path.dirname(GRAPH_FILE), "pagerank_scores.npy")
np.save(output_path, pr)
print(f"PageRank scores saved to {output_path}")
