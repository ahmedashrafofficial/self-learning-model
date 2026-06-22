"""
Real Worker that fine-tunes the Small Local Model using PEFT / LoRA (Low-Rank Adaptation).
It ONLY trains on the reasoning traces collected by crawler.py, avoiding facts.
"""

import os
from pathlib import Path

def start_training():
    try:
        import torch
        from datasets import load_dataset
        from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments
        from peft import LoraConfig, get_peft_model
        from trl import SFTTrainer
    except ImportError:
        print("❌ Missing ML libraries. Run: pip install torch transformers peft trl datasets accelerate")
        return

    dataset_path = "data/datasets/reasoning_sft.jsonl"
    if not os.path.exists(dataset_path):
        print(f"❌ Could not find dataset at {dataset_path}. Run crawler.py first.")
        return

    print("📄 Loading Reasoning Dataset from Crawler...")
    dataset = load_dataset("json", data_files=dataset_path, split="train")

    print("🤖 Downloading & Loading Base Model (Qwen2.5-Coder-1.5B)...")
    model_id = "Qwen/Qwen2.5-Coder-1.5B"
    
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    # Required for causal testing
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # Load model (Optimized for 4GB-8GB VRAM)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, 
        device_map="auto",
        torch_dtype=torch.float16
    )

    print("⚙️ Applying LoRA Adapters (Training reasoning, freezing facts)...")
    lora_config = LoraConfig(
        r=8, 
        lora_alpha=16,
        target_modules=["q_proj", "v_proj"], 
        task_type="CAUSAL_LM",
        bias="none",
        lora_dropout=0.05,
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    print("🔥 Starting the Fine-Tuning Loop...")
    
    # In SFTTrainer, dataset_text_field is the key in our JSONL to perform causal language modeling on.
    # We train ONLY on the "thinking" key so the model learns formatting and logical deduction.
    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset,
        dataset_text_field="thinking", 
        max_seq_length=512,
        args=TrainingArguments(
            per_device_train_batch_size=1,
            gradient_accumulation_steps=4,
            warmup_steps=2,
            max_steps=20, # Very short run to test the pipeline locally
            learning_rate=2e-4,
            fp16=True,
            logging_steps=1,
            output_dir="data/checkpoints",
            optim="adamw_torch"
        ),
    )
    
    trainer.train()
    
    output_path = "data/checkpoints/reasoning_adapter_v1"
    print(f"✅ Training finished! Saving LoRA adapter to {output_path} ...")
    model.save_pretrained(output_path)
    tokenizer.save_pretrained(output_path)
    
    print("🎉 Adapter saved successfully!")
    print("To test it, you can load these safetensors with transformers, or convert to GGUF for Ollama.")

if __name__ == "__main__":
    start_training()
