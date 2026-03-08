import os
import pickle
import numpy as np
import re
from collections import defaultdict
from typing import Dict, List, Any

# Workspace-relative paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, 'data')
INDEX_FILE = os.path.join(DATA_DIR, 'inverted_index.pkl')
DOC_METADATA_FILE = os.path.join(DATA_DIR, 'doc_metadata.pkl')
PAGERANK_FILE = os.path.join(DATA_DIR, 'pagerank_scores.npy')

def tokenize(text):
    # Same tokenizer used in indexing
    text = text.lower()
    tokens = re.split(r'[^a-z0-9]+', text)
    return [t for t in tokens if t and len(t) > 1]

class SearchEngine:
    def __init__(self):
        print("Loading Inverted Index...")
        with open(INDEX_FILE, 'rb') as f:
            self.index = pickle.load(f)
            
        print("Loading Document Metadata...")
        with open(DOC_METADATA_FILE, 'rb') as f:
            self.metadata = pickle.load(f)
            
        print("Loading PageRank Scores...")
        if os.path.exists(PAGERANK_FILE):
            self.pagerank = np.load(PAGERANK_FILE)
            # Normalize PageRank mapping it between 0 and 1 so it's comparable to TF-IDF values
            max_pr = np.max(self.pagerank) if len(self.pagerank) > 0 else 0.0
            if max_pr > 0:
                self.pagerank = self.pagerank / max_pr
        else:
            print("Warning: PageRank scores not found! Run PageRank first. Defaulting to 0.")
            self.pagerank = np.zeros(len(self.metadata))
            
        print("Search Engine Backend Initialized!")

    def search(self, query: str, alpha: float = 0.5, top_k: int = 20) -> List[Dict[str, Any]]:
        """
        Executes a search query.
        alpha: weight given to TF-IDF (1 - alpha is given to PageRank)
        """
        tokens = tokenize(query)
        if not tokens:
            return []

        # Document scores dictionary: doc_id -> tf-idf score
        doc_scores: Dict[int, float] = {}
        
        for term in tokens:
            if term in self.index:
                idf = float(self.index[term]['idf'])
                postings = self.index[term]['postings']
                
                # TF-IDF calculation
                for doc_id_raw, tf_raw in postings.items():
                    doc_id = int(doc_id_raw)
                    tf = float(tf_raw)
                    doc_scores[doc_id] = doc_scores.get(doc_id, 0.0) + (tf * idf)
                    
        if not doc_scores:
            return []
            
        # Normalize TF-IDF scores
        max_tfidf = max(doc_scores.values()) if doc_scores else 1.0
        if max_tfidf == 0: max_tfidf = 1.0
        
        results: List[Dict[str, Any]] = []
        for doc_id, tfidf_score in doc_scores.items():
            # Keyword relevance score (0-1)
            norm_tfidf = tfidf_score / max_tfidf
            
            # Popularity score (0-1)
            doc_pr = self.pagerank[doc_id] if doc_id < len(self.pagerank) else 0.0
            
            # Combine scores: higher alpha gives more weight to the search query itself
            final_score = (alpha * norm_tfidf) + ((1.0 - alpha) * doc_pr)
            
            results.append({
                "doc_id": doc_id,
                "score": final_score,
                "tf_idf_score": norm_tfidf,
                "pagerank_score": doc_pr,
                "metadata": self.metadata[doc_id]
            })
            
        # Sort by final score descending
        results.sort(key=lambda x: x["score"], reverse=True)
        return results[:int(top_k)]

    def reload(self):
        """Reload index, metadata and pagerank from disk (for hot-reload after updates)."""
        print("Reloading index and PageRank from disk...")
        with open(INDEX_FILE, 'rb') as f:
            self.index = pickle.load(f)
        with open(DOC_METADATA_FILE, 'rb') as f:
            self.metadata = pickle.load(f)

        if os.path.exists(PAGERANK_FILE):
            self.pagerank = np.load(PAGERANK_FILE)
            max_pr = np.max(self.pagerank) if len(self.pagerank) > 0 else 0.0
            if max_pr > 0:
                self.pagerank = self.pagerank / max_pr
        else:
            self.pagerank = np.zeros(len(self.metadata))

if __name__ == "__main__":
    # Simple CLI for testing the backend
    engine = SearchEngine()
    
    while True:
        try:
            query = input("\nEnter query (or 'quit' to exit): ")
            if query.lower() == 'quit':
                break
                
            results = engine.search(query, alpha=0.6)
            
            print(f"\nFound {len(results)} results:")
            for i, res in enumerate(results):
                m = res['metadata']
                print(f"{i+1}. {m['title']} (Score: {res['score']:.4f})")
                print(f"   URL: {m['url']}")
                print(f"   Snippet: {m['content']}")
                print(f"   [TF-IDF: {res['tf_idf_score']:.4f} | PR: {res['pagerank_score']:.4f}]")
                print("-")
                
        except KeyboardInterrupt:
            break
