"""
Live background crawler that surfs the internet (StackOverflow) to find real coding problems.
It uses your local Ollama model to act as the 'Teacher' to extract reasoning logic.
Facts go to the DB context. Logic goes to the training dataset.
"""

import json
import httpx
from pathlib import Path
from typing import List, Dict

def crawl_coding_problems_from_web(limit: int = 5) -> List[Dict]:
    """Surfs StackOverflow dynamically to fetch real, active coding problems."""
    print(f"🌍 Surfing the web... fetching top {limit} recent problems from StackOverflow...")
    
    # We use StackExchange API to find highly-voted unanswered questions about Python/Flutter
    url = f"https://api.stackexchange.com/2.3/questions/unanswered?order=desc&sort=votes&tagged=python;flutter&site=stackoverflow&filter=withbody&pagesize={limit}"
    
    try:
        response = httpx.get(url, timeout=10.0)
        response.raise_for_status()
        data = response.json()
        
        problems = []
        for item in data.get("items", []):
            problems.append({
                "url": item["link"],
                "title": item["title"],
                "body": item["body"]
            })
        return problems
    except Exception as e:
        print(f"❌ Failed to surf the web: {e}")
        return []

def synthesize_reasoning_trace(problem: Dict) -> Dict:
    """
    Uses your LOCAL OLLAMA model to generate the <reason> logic from the crawled problem.
    """
    import requests
    
    prompt = f"""You are generating training data.
Look at this real-world problem: {problem['title']}
{problem['body'][:1000]} # Truncating for speed

Format your response exactly like this:
<memory>State what factual API knowledge is needed here.</memory>
<reason>Step-by-step logic on how to approach this problem.</reason>
OUTPUT: Proposed solution logic.
"""
    print(f"🧠 Asking Local Model to analyze: {problem['title']}")
    
    try:
        # Hitting your local Ollama instance instead of OpenAI!
        res = requests.post("http://localhost:11434/api/generate", json={
            "model": "qwen2.5-coder:1.5b", # Using your local model as the teacher for now
            "prompt": prompt,
            "stream": False
        })
        text = res.json().get("response", "")
        
        return {
            "input": prompt,
            "thinking": text, # Raw generated text containing <reason> and <memory>
            "output": "Extracted logic output."
        }
    except Exception as e:
        print(f"❌ Model generation failed: {e}")
        return None

import re
from packages.retrieval.qdrant_client import QdrantClient

def extract_memory_facts(text: str) -> List[str]:
    """Extracts all text within <memory> tags from the trace."""
    return re.findall(r'<memory>(.*?)</memory>', text, re.DOTALL)

def embed_text(text: str) -> List[float]:
    """Hits the local Ollama embeddings API using nomic-embed-text."""
    import requests
    try:
        res = requests.post("http://localhost:11434/api/embeddings", json={
            "model": "nomic-embed-text",
            "prompt": text
        })
        res.raise_for_status()
        return res.json().get("embedding", [])
    except Exception as e:
        print(f"⚠️ Failed to embed text: {e}")
        return []

def run_crawler_pipeline(output_dataset: Path):
    problems = crawl_coding_problems_from_web(limit=3)
    if not problems:
        return
        
    training_data = []
    
    # Initialize Qdrant Client to store our facts
    qdrant = QdrantClient(host="localhost", port=6333)
    memory_count = 0
    
    for p in problems:
        trace = synthesize_reasoning_trace(p)
        if trace:
            # 1. Logic -> Training Dataset
            training_data.append({
                "instruction": p["title"],
                "input": p["body"],
                "thinking": trace["thinking"],
                "output": trace["output"]
            })
            
            # 2. Facts -> Qdrant Memory DB
            facts = extract_memory_facts(trace["thinking"])
            for fact in facts:
                vector = embed_text(fact)
                if vector:
                    # Storing original StackOverflow URL and the fact extracted
                    qdrant.upsert(
                        id_str=fact[:50],  # using a slice of the fact for stable ID hashing
                        vector=vector,
                        payload={
                            "text": fact.strip(),
                            "source_url": p["url"],
                            "problem_title": p["title"]
                        }
                    )
                    memory_count += 1
                    print(f"💾 Saved fact to Qdrant Memory: {fact[:50]}...")
        
    output_dataset.parent.mkdir(parents=True, exist_ok=True)
    with open(output_dataset, "a", encoding="utf-8") as f:
        for t in training_data:
            f.write(json.dumps(t) + "\n")
    
    print(f"✅ Live Crawl finished. Successfully appended {len(training_data)} reasoning traces to dataset!")
    print(f"✅ Memory DB Updated. Pushed {memory_count} new facts into Qdrant for semantic retrieval.")

if __name__ == "__main__":
    run_crawler_pipeline(Path("data/datasets/reasoning_sft.jsonl"))
