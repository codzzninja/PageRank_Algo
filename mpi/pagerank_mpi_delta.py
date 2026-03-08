from mpi4py import MPI
import numpy as np
import time
import socket
import os
import pickle

# ================= MPI SETUP =================
comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

print(f"[Rank {rank}] running on node: {socket.gethostname()}")

# ================= PARAMETERS =================
DAMPING = 0.85
MAX_ITER = 100
TOL = 1e-6
import os
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GRAPH_FILE = os.path.join(BASE_DIR, 'data', 'graph.txt')
METADATA_FILE = os.path.join(BASE_DIR, 'data', 'doc_metadata.pkl')

# ================= UTILITIES =================
def get_node_range(rank, size, N):
    chunk = N // size
    start = rank * chunk
    end = N if rank == size - 1 else (rank + 1) * chunk
    return start, end

# ================= COUNT NODES =================
if rank == 0:
    max_node = 0
    with open(GRAPH_FILE) as f:
        for line in f:
            u, v = map(int, line.split())
            max_node = max(max_node, u, v)
    N = max_node + 1
else:
    N = 0

N = comm.bcast(N, root=0)

# ================= GRAPH PARTITION =================
start, end = get_node_range(rank, size, N)
local_n = end - start

import typing

local_in_edges: typing.List[typing.List[int]] = [[] for _ in range(local_n)]
out_degree: typing.Any = np.zeros(N, dtype=np.int32)

if rank == 0:
    print(f"Total nodes: {N}")

with open(GRAPH_FILE) as f:
    for line in f:
        u, v = map(int, line.split())
        out_degree[u] += 1
        if start <= v < end:
            local_in_edges[v - start].append(u)

comm.Allreduce(MPI.IN_PLACE, out_degree, op=MPI.SUM)

# ================= PAGERANK INIT =================
pr: typing.Any = np.ones(N) / N
local_new_pr: typing.Any = np.zeros(local_n)

start_time = time.time()

# Communication statistics
total_values_sent = 0
total_values_without_delta = 0

# ================= MAIN ITERATION =================
for it in range(MAX_ITER):
    local_new_pr.fill((1 - DAMPING) / N)

    # ---- Local PageRank computation ----
    for i in range(local_n):
        for u in local_in_edges[i]:
            if out_degree[u] > 0:  # type: ignore
                local_new_pr[i] += DAMPING * pr[u] / out_degree[u]  # type: ignore

    pr_old = pr.copy()

    # ---- Gather local PR to root ----
    if rank == 0:
        gathered = np.empty(N)
    else:
        gathered = np.empty(0)

    comm.Gather(local_new_pr, gathered, root=0)

    # ---- DELTA OPTIMIZATION ----
    if rank == 0:
        pr_new = gathered
        delta_mask = np.abs(pr_new - pr_old) > TOL
        changed_indices = np.where(delta_mask)[0]
        changed_values = pr_new[changed_indices]

        num_changed = len(changed_indices)

        total_values_without_delta += N
        total_values_sent += num_changed

        if it % 5 == 0:
            reduction = 100 * (1 - num_changed / N)
            print(
                f"[Delta] Iter {it+1}: "
                f"{num_changed}/{N} updated "
                f"({reduction:.1f}% reduction)"
            )
    else:
        num_changed = 0
        changed_indices = np.empty(0, dtype=int)
        changed_values = np.empty(0, dtype=float)

    # ---- Broadcast delta updates ----
    num_changed = comm.bcast(num_changed, root=0)

    if rank != 0:
        changed_indices = np.empty(num_changed, dtype=int)
        changed_values = np.empty(num_changed, dtype=float)

    comm.Bcast(changed_indices, root=0)
    comm.Bcast(changed_values, root=0)

    pr[changed_indices] = changed_values

    # ---- Convergence check ----
    if rank == 0:
        diff = np.linalg.norm(pr - pr_old, 1)
        print(f"Iteration {it+1}, L1 diff = {diff}")
    else:
        diff = 0.0

    diff = comm.bcast(diff, root=0)

    if diff < TOL:
        if rank == 0:
            print(f"Converged at iteration {it+1}")
        break

# ================= OUTPUT =================
elapsed = time.time() - start_time

if rank == 0:
    # Load metadata for display
    metadata = {}
    if os.path.exists(METADATA_FILE):
        with open(METADATA_FILE, 'rb') as f:
            metadata = pickle.load(f)

    print("\n=== TOP 10 PAGES (DELTA OPTIMIZED) ===")
    top = np.argsort(-pr)[:10]
    for i, node in enumerate(top, 1):
        meta = metadata.get(node, {})
        title = meta.get('title', 'Unknown Title')
        url = meta.get('url', 'Unknown URL')
        print(f"{i}. Node {node}: {pr[node]:.8f}")
        print(f"   Title: {title}")
        print(f"   URL:   {url}")
        print("-" * 30)

    reduction = 100 * (1 - total_values_sent / total_values_without_delta)
    print("\n=== COMMUNICATION STATS ===")
    print(f"Values sent with delta : {total_values_sent}")
    print(f"Values without delta  : {total_values_without_delta}")
    print(f"Network reduction     : {reduction:.2f}%")

    print("\n=== EXECUTION SUMMARY ===")
    print(f"Processes : {size}")
    print(f"Iterations: {it+1}")
    print(f"Total time: {elapsed:.2f}s")

    # Save results
    output_path = os.path.join(BASE_DIR, 'data', 'pagerank_scores.npy')
    try:
        np.save(output_path, pr)
        print(f"PageRank scores saved to {output_path}")
    except Exception as e:
        print(f"Failed to save scores: {e}")

print(f"[Rank {rank}] Finished in {elapsed:.2f}s")
comm.Barrier()
