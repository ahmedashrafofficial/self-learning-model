"""
Real Worker that fine-tunes the Small Local Model using PEFT / LoRA (Low-Rank Adaptation).
Supports the Cognitive Curriculum Distillation pipeline (5 developmental stages).
Each stage produces a focused LoRA adapter that stacks on previous stages.
"""

import os
from pathlib import Path

# Fix for Windows OpenMP / PyArrow silent DLL collision crashes
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# ─── Stage-specific LoRA configurations ──────────────────────────────────────
# Simpler stages need less adapter capacity. Complex stages need more.
STAGE_CONFIGS = {
    1: {"name": "infant",   "r": 4,  "alpha": 8,  "dataset": "data/datasets/stage_1_infant.jsonl",   "max_steps": 30},
    2: {"name": "toddler",  "r": 8,  "alpha": 16, "dataset": "data/datasets/stage_2_toddler.jsonl",  "max_steps": 40},
    3: {"name": "child",    "r": 16, "alpha": 32, "dataset": "data/datasets/stage_3_child.jsonl",     "max_steps": 60},
    4: {"name": "teenager", "r": 16, "alpha": 32, "dataset": "data/datasets/stage_4_teenager.jsonl",  "max_steps": 60},
    5: {"name": "adult",    "r": 32, "alpha": 64, "dataset": "data/datasets/stage_5_adult.jsonl",     "max_steps": 80},
    6: {"name": "architect","r": 64, "alpha": 128, "dataset": "data/datasets/stage_6_architect.jsonl", "max_steps": 100},
    7: {"name": "security", "r": 64, "alpha": 128, "dataset": "data/datasets/stage_7_security.jsonl",  "max_steps": 100},
    8: {"name": "optimizer","r": 64, "alpha": 128, "dataset": "data/datasets/stage_8_optimizer.jsonl", "max_steps": 100},
    9: {"name": "systems",  "r": 64, "alpha": 128, "dataset": "data/datasets/stage_9_systems.jsonl",   "max_steps": 100},
    10:{"name": "reviewer", "r": 64, "alpha": 128, "dataset": "data/datasets/stage_10_reviewer.jsonl", "max_steps": 100},
    11:{"name": "debugger", "r": 64, "alpha": 128, "dataset": "data/datasets/stage_11_debugger.jsonl", "max_steps": 100},
    12:{"name": "refactorer","r": 64, "alpha": 128, "dataset": "data/datasets/stage_12_refactorer.jsonl","max_steps": 100},
    13:{"name": "tester",   "r": 64, "alpha": 128, "dataset": "data/datasets/stage_13_tester.jsonl",   "max_steps": 100},
    14:{"name": "communicator","r": 64,"alpha": 128, "dataset": "data/datasets/stage_14_communicator.jsonl","max_steps": 100},
    15:{"name": "planner",  "r": 64, "alpha": 128, "dataset": "data/datasets/stage_15_planner.jsonl",  "max_steps": 100},
}

# Legacy dataset from crawler.py (still works as a general training source)
LEGACY_DATASET = "data/datasets/reasoning_sft.jsonl"

def start_training(stage: int = 0):
    try:
        _start_training_internal(stage)
    except BaseException as e:
        import traceback
        with open("CRASH_LOG.txt", "w", encoding="utf-8") as f:
            f.write(f"HARD CRASH TRAPPED in start_training:\n{type(e).__name__}: {e}\n")
            f.write(traceback.format_exc())
        print(f"CRITICAL ERROR! Check CRASH_LOG.txt! {e}")
        
def _start_training_internal(stage: int = 0):
    """
    Run LoRA fine-tuning.
    
    Args:
        stage: 1-5 for Cognitive Curriculum stages, 0 for legacy crawler dataset.
    """
    import sys
    print("   [DEBUG] Starting trainer imports...", flush=True)
    try:
        import torch
        print("   [DEBUG] Imported torch", flush=True)
        from datasets import load_dataset
        print("   [DEBUG] Imported load_dataset", flush=True)
        from transformers import AutoModelForCausalLM, AutoTokenizer
        print("   [DEBUG] Imported transformers", flush=True)
        from peft import LoraConfig, get_peft_model
        print("   [DEBUG] Imported peft", flush=True)
        from trl import SFTTrainer, SFTConfig
        print("   [DEBUG] Imported trl", flush=True)
    except ImportError as e:
        import traceback
        print("❌ FAILED TO IMPORT ML LIBRARIES (torch, transformers, peft, trl, datasets)")
        print("This is usually a missing package, or missing Windows DLLs for PyTorch.")
        print("--- FULL TRACEBACK ---")
        traceback.print_exc()
        print("----------------------")
        return

    # ─── Resolve dataset and config ──────────────────────────────────────
    if stage == 0:
        # Legacy mode: train on crawler.py's general reasoning dataset
        dataset_path = LEGACY_DATASET
        lora_r, lora_alpha, max_steps = 8, 16, 20
        adapter_name = "reasoning_adapter_v1"
        stage_label = "Legacy (Crawler)"
    elif stage in STAGE_CONFIGS:
        cfg = STAGE_CONFIGS[stage]
        dataset_path = cfg["dataset"]
        lora_r, lora_alpha, max_steps = cfg["r"], cfg["alpha"], cfg["max_steps"]
        adapter_name = f"adapter_stage{stage}_{cfg['name']}"
        stage_label = f"Stage {stage}: {cfg['name'].upper()}"
    else:
        print(f"❌ Invalid stage {stage}. Use 0 (legacy) or 1-15 (curriculum).")
        return

    if not os.path.exists(dataset_path):
        print(f"❌ Dataset not found: {dataset_path}")
        print(f"   Run distillation_pipeline.py --stage {stage} first to generate training data.")
        return
        
    # ─── Dataset Merging (Cumulative Knowledge) ──────────────────────────
    if stage > 1 and stage in STAGE_CONFIGS:
        print(f"🔄 Merging datasets from Stage 1 to {stage} to prevent catastrophic forgetting...")
        merged_path = f"data/datasets/stage_{stage}_cumulative.jsonl"
        with open(merged_path, "w", encoding="utf-8") as outfile:
            for s in range(1, stage + 1):
                src_path = STAGE_CONFIGS[s]["dataset"]
                if os.path.exists(src_path):
                    with open(src_path, "r", encoding="utf-8") as infile:
                        outfile.write(infile.read())
                        if not outfile.tell() == 0: outfile.write("\n")
        dataset_path = merged_path
        print(f"✅ Created cumulative dataset: {merged_path}")

    print(f"\n{'='*60}")
    print(f"🧒 COGNITIVE CURRICULUM TRAINER — {stage_label}")
    print(f"    Dataset:  {dataset_path}")
    print(f"    LoRA r={lora_r}, alpha={lora_alpha}, steps={max_steps}")
    print(f"{'='*60}\n")

    # ─── Load dataset ────────────────────────────────────────────────────
    print("📄 Loading Training Dataset...")
    dataset = load_dataset("json", data_files=dataset_path, split="train")

    print("🔄 Formatting dataset to ChatML...")
    def format_chatml(example):
        instruction = example.get("instruction", "")
        input_text = example.get("input", "")
        thinking = example.get("thinking", "")
        output = example.get("output", "")
        
        # Combine instruction and input
        user_content = instruction
        if input_text:
            user_content += f"\n\n{input_text}"
            
        # Combine thinking and output
        assistant_content = ""
        if thinking:
            assistant_content += f"{thinking}\n\n"
        assistant_content += output
        
        # ChatML format expected by Qwen
        text = f"<|im_start|>user\n{user_content}<|im_end|>\n<|im_start|>assistant\n{assistant_content}<|im_end|>"
        return {"text": text}
        
    dataset = dataset.map(format_chatml)

    # ─── Load base model ─────────────────────────────────────────────────
    print("🤖 Loading Base Model (Qwen2.5-Coder-1.5B)...")
    model_id = "Qwen/Qwen2.5-Coder-1.5B"
    
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    model = AutoModelForCausalLM.from_pretrained(
        model_id, 
        device_map="auto",
        torch_dtype=torch.float16
    )

    # ─── Apply stage-specific LoRA ───────────────────────────────────────
    print(f"⚙️ Applying LoRA Adapters (r={lora_r}, alpha={lora_alpha})...")
    lora_config = LoraConfig(
        r=lora_r, 
        lora_alpha=lora_alpha,
        target_modules=["q_proj", "v_proj"], 
        task_type="CAUSAL_LM",
        bias="none",
        lora_dropout=0.05,
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # ─── Train ───────────────────────────────────────────────────────────
    print("🔥 Starting the Fine-Tuning Loop...")
    
    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset,
        args=SFTConfig(
            dataset_text_field="text",
            per_device_train_batch_size=1,
            gradient_accumulation_steps=4,
            warmup_steps=2,
            max_steps=max_steps,
            learning_rate=2e-4,
            fp16=True,
            logging_steps=1,
            output_dir="data/checkpoints",
            report_to="none",
            optim="adamw_torch"
        ),
    )
    
    trainer.train()
    
    # ─── Save adapter ────────────────────────────────────────────────────
    output_path = f"data/checkpoints/{adapter_name}"
    print(f"✅ Training finished! Saving LoRA adapter to {output_path} ...")
    model.save_pretrained(output_path)
    tokenizer.save_pretrained(output_path)
    
    print(f"🎉 {stage_label} adapter saved successfully!")
    print(f"   Convert to GGUF and load into Ollama to upgrade your agent's brain.")
    
    # ─── Free VRAM ───────────────────────────────────────────────────────
    print("🧹 Releasing PyTorch VRAM...")
    del model
    del trainer
    import gc
    gc.collect()
    torch.cuda.empty_cache()

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Cognitive Curriculum Trainer")
    parser.add_argument("--stage", type=int, default=0, help="Stage 0=legacy, 1-15=curriculum")
    args = parser.parse_args()
    
    start_training(args.stage)

