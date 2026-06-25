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

You MUST output your response in strict JSON format.
The JSON must contain three keys:
- "memory": A string stating what factual API knowledge is needed.
- "thinking": Step-by-step logic on how to approach this problem.
- "output": The proposed solution code or logic.
"""
    print(f"🧠 Asking Local Model to analyze: {problem['title']}")
    
    try:
        # Hitting your local Ollama instance instead of OpenAI, forcing rigorous JSON outputs!
        res = requests.post("http://localhost:11434/api/generate", json={
            "model": "qwen2.5-coder:1.5b", # Using your local model as the teacher for now
            "prompt": prompt,
            "stream": False,
            "format": "json"
        })
        text = res.json().get("response", "")
        
        parsed = json.loads(text)
        return {
            "input": prompt,
            "thinking": parsed.get("thinking", ""),
            "memory": parsed.get("memory", ""),
            "output": parsed.get("output", "")
        }
    except Exception as e:
        print(f"❌ Model generation failed: {e}")
        return None

import re
from packages.retrieval.qdrant_client import QdrantClient

def extract_memory_facts(trace: Dict) -> List[str]:
    """Extracts the memory fact from the JSON trace safely."""
    mem = trace.get("memory", "")
    if mem:
        return [mem]
    return []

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
    import subprocess
    import time

    def ensure_qdrant_running():
        """Ensures Docker is running and Qdrant is spun up."""
        print("🐳 Checking Docker Daemon status...")
        try:
            subprocess.run(["docker", "info"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except (subprocess.CalledProcessError, FileNotFoundError):
            print("🚀 Docker is offline! Booting Docker Desktop...")
            try:
                # Windows default installation path
                subprocess.Popen([r"C:\Program Files\Docker\Docker\Docker Desktop.exe"])
            except FileNotFoundError:
                print("❌ Docker Desktop not found at default path. Cannot auto-start Qdrant.")
                return False
                
            print("⏳ Waiting for Docker Daemon to initialize (this can take up to 30 seconds)...")
            attempts = 0
            while attempts < 30:
                try:
                    subprocess.run(["docker", "info"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    print("✅ Docker Daemon is online!")
                    break
                except subprocess.CalledProcessError:
                    time.sleep(1)
                    attempts += 1
            else:
                print("❌ Timed out waiting for Docker Daemon.")
                return False

        print("🔍 Checking if Qdrant container is active...")
        res = subprocess.run(["docker", "ps", "--filter", "ancestor=qdrant/qdrant", "--format", "{{.ID}}"], capture_output=True, text=True)
        if not res.stdout.strip():
            print("🏗️ Qdrant not running. Spinning up vector database layer...")
            subprocess.run([
                "docker", "run", "-d", "-p", "6333:6333", "-p", "6334:6334", 
                "--name", "qdrant_memory", "qdrant/qdrant"
            ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            time.sleep(3) # Wait for Qdrant API
        return True

    if ensure_qdrant_running():
        try:
            from packages.retrieval.qdrant_client import QdrantClient
            qdrant = QdrantClient(host="localhost", port=6333)
            print("✅ Vector Database Integration Active.")
        except BaseException as e:
            print(f"⚠️ Qdrant errored out during initialization: {e}")
            qdrant = None
    else:
        qdrant = None
        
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
            if qdrant:
                facts = extract_memory_facts(trace)
                for fact in facts:
                    vector = embed_text(fact)
                    if vector:
                        # Storing original StackOverflow URL and the fact extracted
                        try:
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
                        except BaseException as e:
                            print(f"⚠️ Failed memory upsert: {e}")
        
    output_dataset.parent.mkdir(parents=True, exist_ok=True)
    with open(output_dataset, "a", encoding="utf-8") as f:
        for t in training_data:
            f.write(json.dumps(t) + "\n")
    
    print(f"✅ Live Crawl finished. Successfully appended {len(training_data)} reasoning traces to dataset!")
    print(f"✅ Memory DB Updated. Pushed {memory_count} new facts into Qdrant for semantic retrieval.")

if __name__ == "__main__":
    run_crawler_pipeline(Path("data/datasets/reasoning_sft.jsonl"))
