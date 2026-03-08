# preprocess_snap.py

input_file = r"C:/Users/KUBER/Downloads/Pagerank_Projects (6) (1)/Pagerank_Projects/data/web-Stanford.txt"
output_file = "C:/Users/KUBER/Downloads/Pagerank_Projects (6) (1)/Pagerank_Projects/data/graph.txt"

with open(input_file, "r") as f, open(output_file, "w") as out:
    for line in f:
        if line.startswith("#"):
            continue
        u, v = line.strip().split()
        out.write(f"{u} {v}\n")

print("Preprocessing completed successfully.")
