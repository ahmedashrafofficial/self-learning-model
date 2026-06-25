"""
Real Worker that fine-tunes the Small Local Model using PEFT / LoRA (Low-Rank Adaptation).
Supports the Cognitive Curriculum Distillation pipeline (5 developmental stages).
Each stage produces a focused LoRA adapter that stacks on previous stages.
"""

import os
from pathlib import Path

# Fix for Windows OpenMP / PyArrow silent DLL collision crashes
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"

from packages.dataset_builder.distillation_pipeline import STAGES

STAGE_CONFIGS = {}
for s_num, s_info in STAGES.items():
    r_val = min(4 + (s_num - 1) * 2, 32)
    alpha_val = r_val * 2
    steps = min(30 + (s_num - 1) * 10, 150)
    STAGE_CONFIGS[s_num] = {
        "name": s_info["name"], "dataset": s_info["dataset"],
        "r": r_val, "alpha": alpha_val, "max_steps": steps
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
    if stage == 99:
        dataset_path = "data/datasets/organic_experience.jsonl"
        stage_label = "Stage 99: ORGANIC EXPERIENCE (Real-world Day-to-Day Learning)"
        adapter_name = "organic_adapter"
        if not os.path.exists(dataset_path):
            raise FileNotFoundError(f"Organic dataset {dataset_path} does not exist. Run the Swarm to build experience first.")
        # Organic experience uses an aggressive, wide, but shallow adaptation.
        lora_r = 16
        lora_alpha = 32
        max_steps = 100
        
    elif stage in STAGE_CONFIGS:
        cfg = STAGE_CONFIGS[stage]
        dataset_path = cfg["dataset"]
        lora_r, lora_alpha, max_steps = cfg["r"], cfg["alpha"], cfg["max_steps"]
        adapter_name = f"adapter_stage{stage}_{cfg['name']}"
        stage_label = f"Stage {stage}: {cfg['name'].upper()}"
        
    elif stage == 0:
        dataset_path = LEGACY_DATASET
        lora_r, lora_alpha, max_steps = 16, 16, 60
        adapter_name = "reasoning_adapter_v1"
        stage_label = "LEGACY (Crawler Synthetic)"
        
    else:
        print(f"❌ Invalid stage {stage}. Use 0 (legacy) or 1-15 (curriculum).")
        return

    if not os.path.exists(dataset_path):
        print(f"❌ Dataset not found: {dataset_path}")
        print(f"   Run distillation_pipeline.py --stage {stage} first to generate training data.")
        return
        
    # ─── Dataset Merging (Cumulative Knowledge) ──────────────────────────
    if stage > 1:
        print(f"🔄 Merging all historical datasets up to stage {stage} to prevent catastrophic forgetting...")
        merged_path = f"data/datasets/stage_{stage}_cumulative.jsonl"
        with open(merged_path, "w", encoding="utf-8") as outfile:
            # 1. Merge all curriculum stages up to the current stage (or all 15 if Stage 99)
            for s in range(1, 16):
                if s > stage and stage != 99: 
                    continue
                if s in STAGE_CONFIGS:
                    src_path = STAGE_CONFIGS[s]["dataset"]
                    if os.path.exists(src_path):
                        with open(src_path, "r", encoding="utf-8") as infile:
                            outfile.write(infile.read())
                            if not outfile.tell() == 0: outfile.write("\n")
                            
            # 2. If Stage 99, ALSO append the organic data at the very end
            if stage == 99 and os.path.exists("data/datasets/organic_experience.jsonl"):
                with open("data/datasets/organic_experience.jsonl", "r", encoding="utf-8") as infile:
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
        instruction = str(example.get("instruction", "") or "")
        input_text = str(example.get("input", "") or "")
        
        thinking = example.get("thinking", "")
        if isinstance(thinking, (dict, list)):
            import json
            thinking = json.dumps(thinking, indent=2)
        else:
            thinking = str(thinking or "")
            
        output = example.get("output", "")
        if isinstance(output, (dict, list)):
            import json
            output = json.dumps(output, indent=2)
        else:
            output = str(output or "")
        
        # Combine instruction and input
        user_content = instruction
        if input_text and input_text != "None":
            user_content += f"\n\n{input_text}"
            
        # Combine thinking and output
        assistant_content = ""
        if thinking and thinking != "None":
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

