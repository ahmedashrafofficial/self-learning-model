"""
Real Worker that fine-tunes the Small Local Model using PEFT / LoRA (Low-Rank Adaptation).
Supports the Cognitive Curriculum Distillation pipeline (5 developmental stages).
Each stage produces a focused LoRA adapter that stacks on previous stages.
"""

import os
from pathlib import Path

# ─── Stage-specific LoRA configurations ──────────────────────────────────────
# Simpler stages need less adapter capacity. Complex stages need more.
STAGE_CONFIGS = {
    1: {"name": "infant",   "r": 4,  "alpha": 8,  "dataset": "data/datasets/stage_1_infant.jsonl",   "max_steps": 30},
    2: {"name": "toddler",  "r": 8,  "alpha": 16, "dataset": "data/datasets/stage_2_toddler.jsonl",  "max_steps": 40},
    3: {"name": "child",    "r": 16, "alpha": 32, "dataset": "data/datasets/stage_3_child.jsonl",     "max_steps": 60},
    4: {"name": "teenager", "r": 16, "alpha": 32, "dataset": "data/datasets/stage_4_teenager.jsonl",  "max_steps": 60},
    5: {"name": "adult",    "r": 32, "alpha": 64, "dataset": "data/datasets/stage_5_adult.jsonl",     "max_steps": 80},
}

# Legacy dataset from crawler.py (still works as a general training source)
LEGACY_DATASET = "data/datasets/reasoning_sft.jsonl"

def start_training(stage: int = 0):
    """
    Run LoRA fine-tuning.
    
    Args:
        stage: 1-5 for Cognitive Curriculum stages, 0 for legacy crawler dataset.
    """
    try:
        import torch
        from datasets import load_dataset
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from peft import LoraConfig, get_peft_model
        from trl import SFTTrainer, SFTConfig
    except ImportError:
        print("❌ Missing ML libraries. Run: pip install torch transformers peft trl datasets accelerate")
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
        print(f"❌ Invalid stage {stage}. Use 0 (legacy) or 1-5 (curriculum).")
        return

    if not os.path.exists(dataset_path):
        print(f"❌ Dataset not found: {dataset_path}")
        print(f"   Run distillation_pipeline.py --stage {stage} first to generate training data.")
        return

    print(f"\n{'='*60}")
    print(f"🧒 COGNITIVE CURRICULUM TRAINER — {stage_label}")
    print(f"    Dataset:  {dataset_path}")
    print(f"    LoRA r={lora_r}, alpha={lora_alpha}, steps={max_steps}")
    print(f"{'='*60}\n")

    # ─── Load dataset ────────────────────────────────────────────────────
    print("📄 Loading Training Dataset...")
    dataset = load_dataset("json", data_files=dataset_path, split="train")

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
            dataset_text_field="thinking",
            per_device_train_batch_size=1,
            gradient_accumulation_steps=4,
            warmup_steps=2,
            max_steps=max_steps,
            learning_rate=2e-4,
            fp16=True,
            logging_steps=1,
            output_dir="data/checkpoints",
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

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Cognitive Curriculum Trainer")
    parser.add_argument("--stage", type=int, default=0, help="Stage 0=legacy, 1-5=curriculum")
    args = parser.parse_args()
    
    start_training(args.stage)

