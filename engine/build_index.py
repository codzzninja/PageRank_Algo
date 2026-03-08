import os
import json
import pickle
import math
from collections import defaultdict, Counter
import re

# Use workspace-relative data paths so runtime works for this repo copy
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, 'data')
DATA_FILE = os.path.join(DATA_DIR, 'node_content.jsonl')
INDEX_FILE = os.path.join(DATA_DIR, 'inverted_index.pkl')
DOC_METADATA_FILE = os.path.join(DATA_DIR, 'doc_metadata.pkl')

def tokenize(text):
    # Convert to lowercase and split by non-alphanumeric characters
    text = text.lower()
    tokens = re.split(r'[^a-z0-9]+', text)
    return [t for t in tokens if t and len(t) > 1]

def build_index():
    print("Reading documents and building raw inverted index...")
    
    inverted_index = defaultdict(list)
    doc_lengths = {}
    doc_metadata = {}
    N = 0
    
    if not os.path.exists(DATA_FILE):
        print(f"Error: {DATA_FILE} not found. Please run generate_data.py first.")
        return
        
    with open(DATA_FILE, 'r', encoding='utf-8') as f:
        for line in f:
            node_data = json.loads(line)
            node_id = node_data['node_id']
            
            # Save metadata for search results
            doc_metadata[node_id] = {
                "url": node_data['url'],
                "title": node_data['title'],
                "content": node_data['content'][:150] + "..." # snippet
            }
            
            # Tokenize title and content (giving more weight to title by duplicating its tokens)
            text = node_data['title'] + " " + node_data['title'] + " " + node_data['content']
            tokens = tokenize(text)
            
            N += 1
            doc_lengths[node_id] = len(tokens)
            
            term_counts = Counter(tokens)
                
            for term, count in term_counts.items():
                inverted_index[term].append((node_id, count))
                
            if N % 50000 == 0:
                print(f"Processed {N} documents...")
                
    print(f"Total documents processed: {N}")
    print(f"Total unique terms in index: {len(inverted_index)}")

    print("Calculating TF-IDF weights and finalizing index...")
    
    # Calculate IDF: idf(t) = log(N / df(t))
    idf = {}
    for term, postings in inverted_index.items():
        df = len(postings)
        idf[term] = math.log(N / float(df))
        
    # Store the IDF values inside the index as well so we can use them at query time
    # index format: { "term": {"idf": 1.5, "postings": {node_id: tf, ...}} }
    final_index = {}
    
    for term, postings in inverted_index.items():
        term_idf = idf[term]
        
        # Dictionary mapping doc_id to TF
        tf_postings = {}
        for node_id, count in postings:
            # TF = count / len(doc)
            tf = count / float(doc_lengths[node_id])
            tf_postings[node_id] = tf
            
        final_index[term] = {
            "idf": term_idf,
            "postings": tf_postings
        }

    print("Saving inverted index and document metadata to disk...")
    # Ensure directory exists
    os.makedirs(os.path.dirname(INDEX_FILE), exist_ok=True)
    
    with open(INDEX_FILE, 'wb') as f:
        pickle.dump(final_index, f)
        
    with open(DOC_METADATA_FILE, 'wb') as f:
        pickle.dump(doc_metadata, f)
        
    print(f"Inverted index saved to {INDEX_FILE} ({os.path.getsize(INDEX_FILE) / (1024*1024):.2f} MB)")
    print(f"Document metadata saved to {DOC_METADATA_FILE} ({os.path.getsize(DOC_METADATA_FILE) / (1024*1024):.2f} MB)")
    print("Indexing completed successfully!")

if __name__ == "__main__":
    build_index()
