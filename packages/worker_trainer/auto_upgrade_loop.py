"""
The Continuous Self-Improvement Background Loop (CI/CD for your Local AI).
Supports two modes:
  1. Legacy Mode: watches crawler dataset and rolls out V1, V2, V3...
  2. Curriculum Mode: walks the baby through 15 developmental stages (Infant → Planner)
"""

import os
import json
import subprocess
from pathlib import Path

# FIX: Forcing PyArrow to initialize its threadpools BEFORE `ollama` / `httpx`
# otherwise Windows will silently segmentation-fault on the `datasets` import.
import datasets

from packages.worker_trainer.trainer import start_training, STAGE_CONFIGS
from packages.dataset_builder.distillation_pipeline import get_current_stage, STAGES
from packages.model_runtime.ollama_adapter import OllamaAdapter
from packages.verifier.rules_engine import Verifier

ADAPTER_DIR = Path("data/checkpoints")

def create_gguf_and_push_to_ollama(adapter_name: str, label: str) -> bool:
    """
    1. Converts the raw PyTorch safetensors into a quantized .GGUF adapter.
    2. Writes a dynamic Modelfile pointing to the new GGUF.
    3. Triggers Ollama to hot-swap the model in the background!
    """
    adapter_path = ADAPTER_DIR / adapter_name
    gguf_path = adapter_path / f"{adapter_name}.gguf"

    print(f"🔄 Converting {label} weights to GGUF format...")
    # Requires llama.cpp cloned at the root of the project
    llama_script = Path("llama.cpp/convert_lora_to_gguf.py")
    if not llama_script.exists():
        print(f"❌ Error: {llama_script} not found! Cannot convert to GGUF.")
        return False
        
    try:
        subprocess.run(["python", str(llama_script), str(adapter_path), "--outfile", str(gguf_path)], check=True)
    except Exception as e:
        print(f"❌ Failed to convert PyTorch to GGUF using llama.cpp: {e}")
        return False
    
    print(f"📝 Writing dynamic Modelfile ({label})...")
    modelfile_content = f"""FROM qwen2.5-coder:1.5b
# HOT SWAP: {label}
ADAPTER {gguf_path.absolute()}

SYSTEM \"\"\"You are a self-improving coding agent. 
Use your trained reasoning logic for problem-solving.
For factual knowledge, use your Qdrant/Redis memory tools.\"\"\"
"""
    
    with open("Modelfile", "w", encoding="utf-8") as f:
        f.write(modelfile_content)

    print(f"🚀 Pushing {label} live into Ollama Engine...")
    try:
        subprocess.run(["ollama", "create", "self-learning-coder", "-f", "Modelfile"], check=True)
        print(f"✅ SUCCESS! `ollama run self-learning-coder` upgraded to {label}!")
        return True
    except Exception as e:
        print(f"❌ Failed to push to Ollama: {e}")
        return False

def evaluate_stage(stage_num: int) -> bool:
    """
    Spins up the newly pushed model locally via Ollama.
    Asks it 3 progressively harder programming questions based on its stage.
    If the Sandboxed Verifier confirms all 3 compile and run without syntax errors, it passes!
    """
    
    EXAM_BANK = {
        1: [
            "Write a Python function `def add(a, b): return a + b`. Output only the function.",
            "Write a Python function `def is_even(n): return n % 2 == 0`. Output only the function.",
            "Write a Python function `def multiply(a, b): return a * b`. Output only the function."
        ],
        2: [
            "Write a Python function `factorial(n)` that returns the factorial of n using recursion. Output only the function.",
            "Write a Python function `fibonacci(n)` that returns the nth Fibonacci number. Output only the function.",
            "Write a Python function `reverse_string(s)` that returns the reversed string. Output only the function."
        ],
        3: [
            "Write a Python class `Calculator` with methods `add`, `sub`, `mul`, `div`. Output only the class.",
            "Write a Python function `merge_dicts(d1, d2)` that merges two dictionaries. Output only the function.",
            "Write a Python function `find_max(lst)` that finds the maximum value in a list without using max(). Output only the function."
        ],
        4: [
            "Write a Python function `binary_search(arr, target)` that returns the index of the target in a sorted list. Output only the function.",
            "Write a Python function `bubble_sort(arr)` that sorts a list in place. Output only the function.",
            "Write a Python function `is_palindrome(s)` that checks if a string is a palindrome ignoring spaces. Output only the function."
        ],
        5: [
            "Write a Python function `flatten_list(nested_list)` that recursively flattens a nested list. Output only the function.",
            "Write a Python class `Node` for a binary tree and a function `inorder_traversal(root)`. Output only the code.",
            "Write a Python function `memoize(func)` that acts as a decorator to cache function results. Output only the function."
        ]
    }
    
    # Give stage 5+ the hardest questions for now
    questions = EXAM_BANK.get(stage_num, EXAM_BANK[5])
    
    model = OllamaAdapter(default_model="self-learning-coder")
    verifier = Verifier(project_root=".")
    
    score = 0
    for i, q in enumerate(questions):
        print(f"   [Question {i+1}] Asking model...")
        code, _ = model.generate(
            system_instruction="You are an expert coder. Write only Python code without markdown blocks.",
            messages=[{"role": "user", "content": q}],
            temperature=0.1,
            inject_tools=False
        )
        # Extract python code if it contains markdown blocks
        import re
        match = re.search(r'```python\s*(.*?)\s*```', code, re.DOTALL)
        clean_code = match.group(1) if match else code
        
        # Execute the clean code to see if it even compiles
        passed, _ = verifier.verify_python_snippet(clean_code + "\nprint('compiled')")
        if passed:
            score += 1
            print(f"   ✅ Snippet compiled!")
        else:
            print(f"   ❌ Snippet crashed!")
            
    passing_score = 2
    if score >= passing_score:
        print(f"🌟 EXAM PASSED! Score: {score}/{len(questions)}")
        return True
    else:
        print(f"🛑 EXAM FAILED! Score: {score}/{len(questions)}. Model must repeat Stage {stage_num}.")
        return False

# ─── Curriculum Mode ─────────────────────────────────────────────────────────

def run_curriculum_progression():
    """
    Walks the baby model through the 15 developmental stages.
    For each stage: checks if dataset exists → trains → converts → pushes to Ollama.
    """
    print("\n🧒 COGNITIVE CURRICULUM — Developmental Progression")
    print("="*60)
    
    current_stage = get_current_stage()
    
    if current_stage == 0:
        print("🍼 The baby hasn't been born yet! Generate Stage 1 data first:")
        print("   python -m packages.dataset_builder.distillation_pipeline --stage 1")
        return
    
    # Walk through each completed stage
    for stage_num in range(1, current_stage + 1):
        cfg = STAGE_CONFIGS[stage_num]
        adapter_name = f"adapter_stage{stage_num}_{cfg['name']}"
        adapter_path = ADAPTER_DIR / adapter_name
        
        if (adapter_path / ".passed").exists():
            print(f"✅ Stage {stage_num} ({cfg['name']}): Already trained and PASSED. Skipping.")
            continue
            
        if adapter_path.exists() and not cfg.get("force_retrain"):
            print(f"\n🔥 Stage {stage_num} ({cfg['name']}): PyTorch weights exist, but no exam passed yet. Verifying...")
        else:
            print(f"\n🔥 Stage {stage_num} ({cfg['name']}): Dataset found! Starting PyTorch training...")
            print("🧹 Unloading Ollama from VRAM to prevent GPU Memory Collisions...")
            import time
            subprocess.run(["ollama", "stop", "self-learning-coder"], capture_output=True)
            print("⏳ Waiting 5 seconds for NVIDIA driver to flush VRAM...")
            time.sleep(5)
            start_training(stage=stage_num)
        
        # Extract and push
        label = f"Stage {stage_num}: {cfg['name'].upper()}"
        success = create_gguf_and_push_to_ollama(adapter_name, label)
        if not success:
            print("❌ Aborting curriculum progression due to GGUF/Ollama error.")
            return
            
        # ─── FINAL EXAM GATE ───
        if evaluate_stage(stage_num):
            print(f"🎓 Stage {stage_num} complete! The baby has grown to: {cfg['name'].upper()}")
            (adapter_path / ".passed").touch()
        else:
            print(f"⚠️ Notice: Generating 50 MORE synthetic examples for Stage {stage_num} to reinforce learning...")
            subprocess.run(["python", "-m", "packages.dataset_builder.distillation_pipeline", "--stage", str(stage_num)])
            print("Restarting upgrade loop...")
            return run_curriculum_progression() # Retry
    
    next_stage = current_stage + 1
    if next_stage <= 15:
        print(f"\n📚 Next milestone: Stage {next_stage} ({STAGES[next_stage]['name']})")
        print(f"   Generate data: python -m packages.dataset_builder.distillation_pipeline --stage {next_stage}")
    else:
        print(f"\n🧠 GRADUATION! The model has completed all 15 stages of cognitive development!")

# ─── Legacy Mode ─────────────────────────────────────────────────────────────

def watch_legacy_dataset():
    """Original watchdog that monitors the crawler's reasoning_sft.jsonl."""
    dataset_path = Path("data/datasets/reasoning_sft.jsonl")
    
    print("👀 Legacy Watchdog monitoring crawler dataset...")
    if dataset_path.exists():
        start_training(stage=0)
        create_gguf_and_push_to_ollama("reasoning_adapter_v1", "Legacy V1")

# ─── Main ────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="AI Self-Improvement Loop")
    parser.add_argument("--mode", type=str, default="curriculum", 
                       choices=["curriculum", "legacy"],
                       help="'curriculum' for 15-stage baby growth, 'legacy' for crawler-based upgrades")
    args = parser.parse_args()
    
    if args.mode == "curriculum":
        run_curriculum_progression()
    else:
        watch_legacy_dataset()

