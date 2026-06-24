# Self-Learning AI Pipeline — CLI Cheat Sheet

## 👶 Pipeline A: The Cognitive Curriculum (Structured Growth)
This pipeline walks the small local model through 5 developmental stages using a Teacher LLM.

### MANUAL MODE (Step-by-Step):
```powershell
# 1. Ask the Teacher to generate the Stage 1 dataset
python -m packages.dataset_builder.distillation_pipeline --stage 1

# 2. Train the local model purely on Stage 1 logic
python -m packages.worker_trainer.trainer --stage 1

# 3. Repeat for Stage 2 when ready
python -m packages.dataset_builder.distillation_pipeline --stage 2
python -m packages.worker_trainer.trainer --stage 2

# 4. Generate advanced cognitive stages (6 through 15)
python -m packages.dataset_builder.distillation_pipeline --stage 6
```

### AUTOMATED MODE (Walks through all stages):
```powershell
python -m packages.worker_trainer.auto_upgrade_loop --mode curriculum
```

---

## 🌐 Pipeline B: The Crawler (Daily Real-World Experience)
This pipeline continuously trains the model on new GitHub/StackOverflow issues.

### MANUAL MODE:
```powershell
# 1. Send the web crawler out to grab internet coding issues
python -m packages.dataset_builder.crawler

# 2. Train the local model on the raw crawler traces (Legacy Stage 0)
python -m packages.worker_trainer.trainer --stage 0
```

### AUTOMATED MODE:
```powershell
# You leave this running in Terminal Tab A
python -m packages.worker_trainer.auto_upgrade_loop --mode legacy

# You run this occasionally in Terminal Tab B
python -m packages.dataset_builder.crawler
```

---

## ⚙️ GGUF Conversion Note
When the auto-upgrade loop runs, it uses `llama.cpp` to convert PyTorch adapters into GGUF format so Ollama can hot-swap them.
The script looks for `/llama.cpp/convert_lora_to_gguf.py`.
Make sure `llama.cpp` is cloned inside the root of this project.
