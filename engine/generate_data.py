import os
import random
import json

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, 'data')
OUTPUT_FILE = os.path.join(DATA_DIR, 'node_content.jsonl')
NUM_NODES = 281904

TOPICS = [
    "distributed systems", "machine learning", "cloud computing", "artificial intelligence",
    "parallel computing", "data science", "web development", "databases",
    "computer networks", "cybersecurity", "software engineering", "quantum computing",
    "robotics", "computer vision", "natural language processing", "operating systems",
    "algorithms", "data structures", "compilers", "computer architecture", "cryptography",
    "human-computer interaction", "graphics", "virtual reality", "augmented reality",
    "internet of things", "bioinformatics", "computational biology", "game theory"
]

ADJECTIVES = ["advanced", "modern", "introduction to", "fundamentals of", "applied", 
              "scalable", "secure", "high-performance", "efficient", "robust", 
              "intelligent", "reliable", "distributed", "theoretical"]

def generate_data():
    print(f"Generating synthetic content for {NUM_NODES} nodes...")
    
    # Ensure directory exists
    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        for i in range(NUM_NODES):
            topic = random.choice(TOPICS)
            adj = random.choice(ADJECTIVES)
            title = f"{adj.title()} {topic.title()}"
            
            # Less noise: only 1-2 extra related topics
            num_keywords = random.randint(1, 2)
            keywords = random.sample(TOPICS, k=num_keywords)
            if topic not in keywords:
                keywords[0] = topic
                
            content = f"This page discusses {title.lower()}. Key topics include {', '.join(keywords)}. "
            content += f"Learn about the principles of {topic} research at Stanford and elsewhere."
            
            # create a somewhat realistic URL based on topic
            url_slug = topic.replace(" ", "-")
            url = f"https://cs.stanford.edu/courses/cs{random.randint(100, 399)}/{url_slug}/page{i}.html"
            
            node_data = {
                "node_id": i,
                "url": url,
                "title": title,
                "content": content
            }
            f.write(json.dumps(node_data) + '\n')
            
            if (i + 1) % 50000 == 0:
                print(f"Generated {i + 1} pages...")
                
    print(f"Successfully generated {NUM_NODES} synthetic pages to {OUTPUT_FILE}")

if __name__ == "__main__":
    generate_data()
