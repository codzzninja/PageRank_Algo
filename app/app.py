from flask import Flask, render_template, request, jsonify
import sys
import os
import subprocess
import time

# Add parent directory to path to import engine
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

print("Starting Flask Search Application...")
app = Flask(__name__)

# Try to initialize the search engine if data exists
try:
    from engine.search import SearchEngine
    engine = SearchEngine()
except FileNotFoundError as e:
    print(f"File Not Found: {e}. You need to run Phase 1 generation scripts first.")
    engine = None
# Import realtime updater for incremental ingestion
try:
    from engine import realtime_updater
except Exception:
    realtime_updater = None

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/search')
def search():
    query = request.args.get('q', '')
    if not query:
        return render_template('index.html')
        
    if engine is None:
        return render_template('results.html', query=query, results=[], error="Search engine data not found. Please generate the index and pagerank first.")
        
    # Get results, alpha=0.8 means 80% TF-IDF, 20% PageRank
    print(f"DEBUG: Search query received: '{query}'")
    results = engine.search(query, alpha=0.8, top_k=20)
    
    return render_template('results.html', query=query, results=results)


# ---------- PageRank computation helpers and routes ----------

def run_pagerank(mode: str, mpi_procs: int = 4):
    """Execute one of the PageRank scripts and return its output and elapsed time.
    mode can be 'sequential', 'mpi' or 'mpi_delta'.
    """
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if mode == 'sequential':
        script = os.path.join(base, 'sequential', 'pagerank_seq.py')
        cmd = [sys.executable, script]
    elif mode == 'parallel' or mode == 'mpi':
        script = os.path.join(base, 'mpi', 'pagerank_mpi.py')
        cmd = ['mpiexec', '-n', str(mpi_procs), sys.executable, script]
    elif mode == 'distributed' or mode == 'mpi_delta':
        script = os.path.join(base, 'mpi', 'pagerank_mpi_delta.py')
        cmd = ['mpiexec', '-n', str(mpi_procs), sys.executable, script]
    else:
        return f"unknown mode: {mode}", 0.0

    try:
        start = time.time()
        proc = subprocess.run(cmd, capture_output=True, text=True)
        elapsed = time.time() - start
        out = proc.stdout + proc.stderr
    except Exception as e:
        elapsed = 0.0
        out = str(e)
    return out, elapsed


@app.route('/compute')
def compute():
    """Endpoint that invokes a PageRank implementation and reloads the engine."""
    mode = request.args.get('mode', 'sequential')
    mpi_procs = int(request.args.get('procs', 4))
    query = request.args.get('q', '') # Get optional query

    output, elapsed = run_pagerank(mode, mpi_procs)
    print(f"DEBUG: Compute mode: {mode}, Elapsed: {elapsed:.2f}s, Query: '{query}'")
    
    # Reload engine to get new scores
    if engine is not None:
        engine.reload()

    # Parse output to extract top results for simulation
    top_global = [] # Renamed for clarity
    iterations = 0
    size = 0
    
    try:
        # Extract metadata like iterations and total nodes from logs
        import re
        iter_match = re.search(r"Converged at iteration (\d+)", output)
        if not iter_match: # Try alternate format for seq
            iter_match = re.search(r"Iteration (\d+), diff", output, re.MULTILINE)
        
        size_match = re.search(r"Number of nodes: (\d+)", output)
        if not size_match:
            size_match = re.search(r"Total nodes: (\d+)", output)
            
        iterations = int(iter_match.group(1)) if iter_match else 10
        size = int(size_match.group(1)) if size_match else 281904

        # Extract top global pages
        sections = re.split(r"-{10,}", output)
        for section in sections:
            match = re.search(r"\d+\. Node (\d+): ([\d\.]+)\s+Title:\s+(.*)\s+URL:\s+(.*)", section)
            if match:
                top_global.append({
                    'node_id': match.group(1),
                    'score': float(match.group(2)),
                    'title': match.group(3).strip(),
                    'url': match.group(4).strip()
                })
    except Exception as e:
        print(f"Error parsing simulation output: {e}")

    # NEW: If a query was provided, perform a search now with the new weights
    query_results = []
    if query and engine:
        query_results = engine.search(query, alpha=0.8, top_k=10)

    return render_template('compute.html', 
                           mode=mode, 
                           output=output, 
                           time=elapsed,
                           top_results=top_global, # Backwards compatibility/Global Top
                           query_results=query_results,
                           query=query,
                           iterations=iterations,
                           size=size)


@app.route('/ingest', methods=['POST'])
def ingest():
    """Ingest a new document (JSON) and trigger a lightweight incremental update."""
    if not request.is_json:
        return jsonify({'error': 'Expecting application/json'}), 400

    node = request.get_json()
    if realtime_updater is None:
        return jsonify({'error': 'Realtime updater not available'}), 500

    try:
        realtime_updater.ingest_document(node)
        # Hot-reload search engine data
        if engine is not None:
            engine.reload()
        return jsonify({'status': 'ok'}), 200
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, port=5000)
