# graph_stats.py
nodes = set()
edges = 0

with open("C:/Users/KUBER/Downloads/Pagerank_Projects (6) (1)/Pagerank_Projects/data/graph.txt") as f:
    for line in f:
        u, v = map(int, line.split())
        nodes.add(u)
        nodes.add(v)
        edges += 1

print("Nodes:", len(nodes))
print("Edges:", edges)
