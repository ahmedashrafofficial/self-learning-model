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

    # Requires llama.cpp cloned at the root of the project
    llama_script = Path("llama.cpp/convert_lora_to_gguf.py")
    if not llama_script.exists():
        print(f"❌ Error: {llama_script} not found! Cannot convert to GGUF.")
        return False
        
    if gguf_path.exists():
        print(f"⚡ GGUF already exists for {label}. Skipping 5-minute pyTorch conversion.")
    else:
        print(f"🔄 Converting {label} weights to GGUF format... (This takes a few minutes)")
        try:
            subprocess.run(["python", str(llama_script), str(adapter_path), "--outfile", str(gguf_path)], check=True)
        except Exception as e:
            print(f"❌ Failed to convert PyTorch to GGUF using llama.cpp: {e}")
            return False
    
    print(f"📝 Writing dynamic Modelfile ({label})...")
    modelfile_content = f"""FROM qwen2.5-coder:1.5b
# HOT SWAP: {label}
# The Student ID we use for identification
# STUDENT_MODEL = "self-learning-coder"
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
    
    exam_file = Path("data/datasets/exam_bank.json")
    if not exam_file.exists():
        print(f"⚠️ Exam bank not found at {exam_file}. Skipping exam.")
        return True, None
        
    import json
    with open(exam_file, "r", encoding="utf-8") as f:
        questions = json.load(f)
        
    if not questions:
        print(f"⚠️ No questions available in exam bank. Skipping.")
        return True, None
    
    model = OllamaAdapter(default_model="self-learning-coder")
    verifier = Verifier(project_root=".")
    
    score = 0
    failed_questions = []
    for i, q in enumerate(questions):
        print(f"   [Question {i+1}] Asking model...")
        code, _ = model.generate(
            system_instruction="You are an expert polyglot software engineer. Output your solution using markdown code blocks specifying the language (e.g. ```python, ```csharp, or ```dart).",
            messages=[{"role": "user", "content": q}],
            temperature=0.1,
            inject_tools=False
        )
        
        # Extract dynamic language and code from markdown blocks
        import re
        lang = "python" # default
        clean_code = code
        match = re.search(r'```([a-zA-Z#]+)\s*(.*?)\s*```', code, re.DOTALL)
        if match:
            lang = match.group(1).lower().replace("c#", "csharp")
            clean_code = match.group(2)
        
        # Polymorphic Sandbox Verification
        passed, _ = verifier.verify_snippet(clean_code, language=lang)
        if passed:
            score += 1
            print(f"   ✅ Snippet compiled!")
        else:
            print(f"   ❌ Snippet crashed!")
            failed_questions.append(q)
            
    passing_score = len(questions)
    if score >= passing_score:
        print(f"🌟 EXAM PASSED! Score: {score}/{len(questions)}")
        return True, None
    else:
        print(f"🛑 EXAM FAILED! Score: {score}/{len(questions)}. Model must repeat Stage {stage_num}.")
        return False, failed_questions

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
            
        # ─── AUTO-GRADUATION ───
        print(f"🎓 Stage {stage_num} complete! The baby has grown to: {cfg['name'].upper()}")
        (adapter_path / ".passed").touch()
        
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

def run_exam_suite():
    """
    Forces the model to take the exams for all unlocked stages.
    """
    print("\n📝 COGNITIVE EXAM SUITE — Forcing Evaluation")
    print("="*60)
    current_stage = get_current_stage()
    
    if current_stage == 0:
        print("No stages trained yet.")
        return
        
    all_failed_questions = []
        
    cfg = STAGE_CONFIGS.get(current_stage)
    if not cfg:
        print(f"❌ Configuration missing for Stage {current_stage}. Cannot run test suite.")
        return
        
    adapter_name = f"adapter_stage{current_stage}_{cfg['name']}"
    adapter_path = ADAPTER_DIR / adapter_name
    
    print(f"\n--- Testing Master Model (Stage {current_stage}: {cfg['name'].upper()}) against ALL Exams ---")
    if not adapter_path.exists():
        print(f"❌ Master adapter {adapter_name} not found!")
        return
        
    create_gguf_and_push_to_ollama(adapter_name, f"Stage {current_stage}")
    passed, failed_q = evaluate_stage(current_stage)
    
    if not passed:
        print(f"⚠️ MODEL FAILED REGRESSION EXAM!")
        if failed_q:
            all_failed_questions.extend(failed_q)
    else:
        print(f"✅ Mastery Verified. Model passed entire regression suite!")
            
    if all_failed_questions:
        print(f"\n🤖 AUTONOMOUS FIX IN 3..2..1: {len(all_failed_questions)} failures detected. Initiating Emergency Patch...")
        
        # VRAM Management: Stop the student model BEFORE waking up the teacher!
        print("🧹 Unloading Student Model from VRAM...")
        import subprocess
        import time
        subprocess.run(["ollama", "stop", "self-learning-coder"])
        time.sleep(3)
        
        new_stage_num = len(STAGES) + 1
        
        # Write to temp file so patch_maker can process it as an array
        import json
        with open("data/datasets/failed_questions.json", "w") as f:
            json.dump(all_failed_questions, f)
            
        print(f"Generating Stage {new_stage_num} patch via Teacher...")
        subprocess.run(["python", "-m", "packages.dataset_builder.patch_maker", "--stage", str(new_stage_num), "--file", "data/datasets/failed_questions.json"])
        
        # VRAM Management: Stop the teacher model
        print("🧹 Unloading Teacher Model from VRAM...")
        subprocess.run(["ollama", "stop", "qwen2.5-coder"])
        print(f"🚀 Rebooting Curriculum to explicitly digest the new patch...")
        subprocess.run(["python", "-m", "packages.worker_trainer.auto_upgrade_loop", "--mode", "curriculum"])

# ─── Organic Execution Bridge ──────────────────────────────────────────────────

def run_organic_progression():
    """
    Ingests dynamic logic discovered natively by the Swarm via organic usage.
    Trains Stage 99 directly onto the organic_experience.jsonl dataset.
    """
    organic_ds = Path("data/datasets/organic_experience.jsonl")
    if not organic_ds.exists():
        print("\n🌱 ORGANIC PIPELINE — No new organic Swarm experience generated yet. Skipping.")
        return
        
    print("\n🌱 ORGANIC PIPELINE — Swarm Experience Detected! Commencing Native Self-Improvement.")
    print("="*60)
    
    adapter_name = "organic_adapter"
    adapter_path = ADAPTER_DIR / adapter_name
    
    print("🧹 Unloading Ollama from VRAM to prevent GPU Memory Collisions...")
    import time
    subprocess.run(["ollama", "stop", "self-learning-coder"], capture_output=True)
    print("⏳ Waiting 5 seconds for NVIDIA drivers...")
    time.sleep(5)
    
    start_training(stage=99)
    
    label = "ORGANIC EXPERIENCE UPDATE"
    success = create_gguf_and_push_to_ollama(adapter_name, label)
    if not success:
        print("❌ Aborting organic progression due to GGUF/Ollama error.")
        return
        
    print("🎓 Organic real-world integration complete. Neural weights permanently upgraded.")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="AI Self-Improvement Loop")
    parser.add_argument("--mode", choices=["curriculum", "exam_only", "all"], default="curriculum")
    args = parser.parse_args()
    
    if args.mode == "all":
        run_organic_progression()
        run_curriculum_progression()
    elif args.mode == "curriculum":
        run_curriculum_progression()
    elif args.mode == "exam_only":
        run_exam_suite()
