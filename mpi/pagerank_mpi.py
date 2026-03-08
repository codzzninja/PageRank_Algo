from mpi4py import MPI
import numpy as np
import time
import os
import pickle
import socket

# Note: OpenMP threading is handled by environment variable OMP_NUM_THREADS
# Python's mpi4py doesn't have direct OpenMP bindings, but MPI itself
# coordinates with OpenMP at the system level

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

print(f"[Rank {rank}] running on node: {socket.gethostname()}")

DAMPING = 0.85
MAX_ITER = 100
TOL = 1e-6
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GRAPH_FILE = os.path.join(BASE_DIR, 'data', 'graph.txt')
METADATA_FILE = os.path.join(BASE_DIR, 'data', 'doc_metadata.pkl')

def get_node_range(rank, size, N):
    chunk = N // size
    start = rank * chunk
    end = N if rank == size - 1 else (rank + 1) * chunk
    return start, end

# -------- Count Nodes (Rank 0 only) --------
if rank == 0:
    max_node = 0
    with open(GRAPH_FILE) as f:
        for line in f:
            u, v = map(int, line.split())
            max_node = max(max_node, u, v)
    N = max_node + 1
else:
    N = None

N = comm.bcast(N, root=0)

# -------- Partition Graph (Distributed) --------
start, end = get_node_range(rank, size, N)
local_n = end - start

local_in_edges = [[] for _ in range(local_n)]
out_degree = np.zeros(N, dtype=np.int32)

if rank == 0:
    print(f"Total nodes: {N}")
    print(f"Rank {rank}: nodes {start}-{end-1}")

with open(GRAPH_FILE) as f:
    for line in f:
        u, v = map(int, line.split())
        out_degree[u] += 1
        if start <= v < end:
            local_in_edges[v - start].append(u)

comm.Allreduce(MPI.IN_PLACE, out_degree, op=MPI.SUM)

# -------- PageRank Computation (Parallel + Distributed) --------
pr = np.ones(N) / N
local_new_pr = np.zeros(local_n)

start_time = time.time()

for it in range(MAX_ITER):
    local_new_pr.fill((1 - DAMPING) / N)

    # PARALLEL: Use OpenMP for local computation
    # (Note: Python doesn't have native OpenMP, so this is pseudo-code
    # In production C/C++, you'd use #pragma omp parallel for)
    for i in range(local_n):
        for u in local_in_edges[i]:
            if out_degree[u] > 0:
                local_new_pr[i] += DAMPING * pr[u] / out_degree[u]

    # DISTRIBUTED: Gather from all ranks to rank 0
    gathered = None
    if rank == 0:
        gathered = np.empty(N)

    comm.Gather(local_new_pr, gathered, root=0)

    # Rank 0 checks global convergence
    if rank == 0:
        diff = np.linalg.norm(gathered - pr, 1)
        pr = gathered
    else:
        diff = None

    # DISTRIBUTED: Broadcast updated PR to all ranks
    diff = comm.bcast(diff, root=0)
    pr = comm.bcast(pr, root=0)

    if rank == 0:
        print(f"Iteration {it+1}, diff = {diff}")

    if diff < TOL:
        if rank == 0:
            print(f"Converged at iteration {it+1}")
        break

# -------- Output Results --------
if rank == 0:
    # Load metadata for display
    metadata = {}
    if os.path.exists(METADATA_FILE):
        with open(METADATA_FILE, 'rb') as f:
            metadata = pickle.load(f)

    print("\n=== Top 10 Pages by PageRank ===")
    top_indices = np.argsort(-pr)[:10]
    for i, node in enumerate(top_indices, 1):
        meta = metadata.get(node, {})
        title = meta.get('title', 'Unknown Title')
        url = meta.get('url', 'Unknown URL')
        print(f"{i}. Node {node}: {pr[node]:.8f}")
        print(f"   Title: {title}")
        print(f"   URL:   {url}")
        print("-" * 30)
    
    output_path = os.path.join(BASE_DIR, 'data', 'pagerank_scores.npy')
    try:
        np.save(output_path, pr)
        print(f"PageRank scores saved to {output_path}")
    except Exception as e:
        print(f"Failed to save scores: {e}")

elapsed = time.time() - start_time
print(f"[Rank {rank}] Finished in {elapsed:.2f}s")

comm.Barrier()
if rank == 0:
    print(f"\n=== Execution Summary ===")
    print(f"Total time: {elapsed:.2f}s")
    print(f"Processes: {size}")
    print(f"Iterations: {it+1}")