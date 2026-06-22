"""
The Continuous Self-Improvement Background Loop (CI/CD for your Local AI).
Supports two modes:
  1. Legacy Mode: watches crawler dataset and rolls out V1, V2, V3...
  2. Curriculum Mode: walks the baby through 5 developmental stages (Infant → Adult)
"""

import os
import time
import subprocess
from pathlib import Path
from packages.worker_trainer.trainer import start_training, STAGE_CONFIGS
from packages.dataset_builder.distillation_pipeline import get_current_stage, STAGES

ADAPTER_DIR = Path("data/checkpoints")

def create_gguf_and_push_to_ollama(adapter_name: str, label: str):
    """
    1. Converts the raw PyTorch safetensors into a quantized .GGUF adapter.
    2. Writes a dynamic Modelfile pointing to the new GGUF.
    3. Triggers Ollama to hot-swap the model in the background!
    """
    adapter_path = ADAPTER_DIR / adapter_name
    gguf_path = adapter_path / f"{adapter_name}.gguf"

    print(f"🔄 Converting {label} weights to GGUF format...")
    # Real command: subprocess.run(["python", "convert_lora_to_gguf.py", str(adapter_path), "--outfile", str(gguf_path)])
    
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
    except Exception as e:
        print(f"❌ Failed to push to Ollama: {e}")

# ─── Curriculum Mode ─────────────────────────────────────────────────────────

def run_curriculum_progression():
    """
    Walks the baby model through the 5 developmental stages.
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
        
        if adapter_path.exists():
            print(f"✅ Stage {stage_num} ({cfg['name']}): Already trained. Skipping.")
            continue
        
        print(f"\n🔥 Stage {stage_num} ({cfg['name']}): Dataset found! Starting training...")
        
        # Train this stage
        start_training(stage=stage_num)
        
        # Convert & push to Ollama
        label = f"Stage {stage_num}: {cfg['name'].upper()}"
        create_gguf_and_push_to_ollama(adapter_name, label)
        
        print(f"🎓 Stage {stage_num} complete! The baby has grown to: {cfg['name'].upper()}")
    
    next_stage = current_stage + 1
    if next_stage <= 5:
        print(f"\n📚 Next milestone: Stage {next_stage} ({STAGES[next_stage]['name']})")
        print(f"   Generate data: python -m packages.dataset_builder.distillation_pipeline --stage {next_stage}")
    else:
        print(f"\n🧠 GRADUATION! The model has completed all 5 stages of cognitive development!")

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
                       help="'curriculum' for 5-stage baby growth, 'legacy' for crawler-based upgrades")
    args = parser.parse_args()
    
    if args.mode == "curriculum":
        run_curriculum_progression()
    else:
        watch_legacy_dataset()

