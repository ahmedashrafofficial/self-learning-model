"""
Cognitive Curriculum Distillation Pipeline
==========================================
Teaches our small local model (Qwen 1.5B) to "grow up" through 5 developmental stages,
each guided by a powerful Teacher LLM (GLM, DeepSeek, Claude, or local large model).

Stage 1: Infant    — Pattern imitation (simple code completion)
Stage 2: Toddler   — Tool discovery (when to use tools vs answer directly)
Stage 3: Child     — Reasoning chains (multi-step logical decomposition)
Stage 4: Teenager  — Self-correction (learning from errors and tracebacks)
Stage 5: Adult     — Autonomous mastery (full end-to-end task execution)
Stage 6: Architect — Clean Architecture & Pattern adherence (SafeHerRide)
Stage 7: Security  — Vulnerability detection & secure coding
Stage 8: Optimizer — Performance bottleneck identification & optimization
Stage 9: Systems   — Distributed system design & scaling patterns
Stage 10: Reviewer — Expert code review & anti-pattern detection
Stage 11: Debugger — Systematic debugging & traceback analysis
Stage 12: Refactorer — Code smell identification & safe transformations
Stage 13: Tester — Test strategy, boundary testing & regression prevention
Stage 14: Communicator — Technical writing, docs & explaining decisions
Stage 15: Planner — Task estimation, prioritization & delivery planning
"""

import json
import requests
from pathlib import Path
from typing import List, Dict, Optional

# ─── Configuration ────────────────────────────────────────────────────────────

STAGES = {
    1: {"name": "infant",   "dataset": "data/datasets/stage_1_infant.jsonl"},
    2: {"name": "toddler",  "dataset": "data/datasets/stage_2_toddler.jsonl"},
    3: {"name": "child",    "dataset": "data/datasets/stage_3_child.jsonl"},
    4: {"name": "teenager", "dataset": "data/datasets/stage_4_teenager.jsonl"},
    5: {"name": "adult",    "dataset": "data/datasets/stage_5_adult.jsonl"},
    6: {"name": "architect","dataset": "data/datasets/stage_6_architect.jsonl"},
    7: {"name": "security", "dataset": "data/datasets/stage_7_security.jsonl"},
    8: {"name": "optimizer","dataset": "data/datasets/stage_8_optimizer.jsonl"},
    9: {"name": "systems",  "dataset": "data/datasets/stage_9_systems.jsonl"},
    10:{"name": "reviewer", "dataset": "data/datasets/stage_10_reviewer.jsonl"},
    11:{"name": "debugger", "dataset": "data/datasets/stage_11_debugger.jsonl"},
    12:{"name": "refactorer","dataset": "data/datasets/stage_12_refactorer.jsonl"},
    13:{"name": "tester",   "dataset": "data/datasets/stage_13_tester.jsonl"},
    14:{"name": "communicator","dataset": "data/datasets/stage_14_communicator.jsonl"},
    15:{"name": "planner",  "dataset": "data/datasets/stage_15_planner.jsonl"},
}

# ─── Teacher Interface ───────────────────────────────────────────────────────

def ask_teacher(prompt: str, provider: str = "ollama", model: str = "qwen2.5-coder:1.5b") -> Optional[str]:
    """
    Sends a prompt to the Teacher LLM and returns its response.
    Supports multiple providers so you can swap in GLM 5.2, DeepSeek, Claude, etc.
    """
    try:
        if provider == "ollama":
            res = requests.post("http://localhost:11434/api/generate", json={
                "model": model,
                "prompt": prompt,
                "stream": False
            }, timeout=None)  # Infinite timeout: let the local 30B model think as long as it needs!
            return res.json().get("response", "")

        elif provider == "openai_compatible":
            # Works with GLM, DeepSeek, OpenRouter, etc.
            # Set your API key and base URL in environment variables
            import os
            api_key = os.environ.get("TEACHER_API_KEY", "")
            base_url = os.environ.get("TEACHER_BASE_URL", "https://open.bigmodel.cn/api/paas/v4")
            
            res = requests.post(f"{base_url}/chat/completions", 
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json={
                    "model": model,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.7
                },
                timeout=120
            )
            return res.json()["choices"][0]["message"]["content"]
        
        else:
            print(f"❌ Unknown provider: {provider}")
            return None
            
    except Exception as e:
        print(f"❌ Teacher failed: {e}")
        return None

# ─── Stage 1: Infant — Pattern Imitation ─────────────────────────────────────

def generate_stage_1_infant(teacher_provider: str, teacher_model: str, count: int = 100):
    """
    🍼 The baby learns to babble code.
    Teacher generates simple fill-in-the-blank code completions.
    """
    print(f"🍼 Stage 1: Generating {count} pattern imitation examples...")
    
    prompt_template = """Generate {n} simple Python code completion exercises.
For each one, provide:
1. A partial function with a blank (marked as ___) 
2. The correct completion

Format each as JSON on one line:
{{"instruction": "Complete the function", "input": "def add(a, b):\\n    return ___", "thinking": "The function adds two numbers, so the blank should be a + b", "output": "a + b"}}

Generate {n} diverse examples covering: math, string manipulation, list operations, file I/O, class methods.
Output ONLY the JSON lines, one per line. No markdown."""

    response = ask_teacher(prompt_template.format(n=count), teacher_provider, teacher_model)
    if not response:
        return
    
    _save_training_data(1, response)

# ─── Stage 2: Toddler — Tool Discovery ──────────────────────────────────────

def generate_stage_2_toddler(teacher_provider: str, teacher_model: str, count: int = 80):
    """
    🚶 The toddler learns that pointing at things (calling tools) gets results.
    Teacher generates scenarios where the model must choose: answer directly OR call a tool.
    """
    print(f"🚶 Stage 2: Generating {count} tool-discovery examples...")
    
    prompt_template = """Generate {n} coding scenarios. For each, the AI must decide:
- If it KNOWS the answer with certainty → answer directly
- If it NEEDS to look something up → call a tool like search_memory or get_file

Format each as JSON on one line:
{{"instruction": "What does the UserService.create method do?", "input": "I need to understand a specific method in the codebase", "thinking": "<reason>I don't have the codebase loaded. I should NOT guess. I must call get_file to read the actual source code before answering.</reason>", "output": "TOOL::{{\\\"name\\\": \\\"get_file\\\", \\\"args\\\": {{\\\"path\\\": \\\"src/services/user_service.py\\\"}}}}"}}

Mix of scenarios:
- 40% should require tool calls (reading files, searching memory, running tests)
- 40% should be answerable directly (basic Python syntax, well-known patterns)  
- 20% should be TRAP questions that LOOK simple but actually need a tool call

Output ONLY the JSON lines, one per line. No markdown."""

    response = ask_teacher(prompt_template.format(n=count), teacher_provider, teacher_model)
    if not response:
        return
    
    _save_training_data(2, response)

# ─── Stage 3: Child — Reasoning Chains ──────────────────────────────────────

def generate_stage_3_child(teacher_provider: str, teacher_model: str, count: int = 60):
    """
    🧒 The child learns to explain WHY with multi-step reasoning.
    Teacher generates problems requiring 3-5 logical steps before writing code.
    """
    print(f"🧒 Stage 3: Generating {count} reasoning chain examples...")
    
    prompt_template = """Generate {n} coding problems that require multi-step reasoning.
Each problem must need 3-5 logical deduction steps BEFORE writing any code.

Format each as JSON on one line:
{{"instruction": "Fix the N+1 query problem in the order listing endpoint", "input": "The orders page loads slowly, taking 3 seconds for 100 orders", "thinking": "<reason>Step 1: An N+1 query means we query the DB once for the list, then once per item for related data.</reason>\\n<reason>Step 2: I need to find the loop that triggers individual queries inside the list iteration.</reason>\\n<reason>Step 3: The fix is to use eager loading (Include/join) to fetch related data in a single query.</reason>\\n<reason>Step 4: I should verify the fix doesn't break any existing filters on the related data.</reason>", "output": "Replace the lazy-loaded loop with an eager-loaded Include() call and verify existing filters still apply."}}

Topics: debugging, refactoring, performance optimization, security fixes, API design.
Output ONLY the JSON lines, one per line. No markdown."""

    response = ask_teacher(prompt_template.format(n=count), teacher_provider, teacher_model)
    if not response:
        return
    
    _save_training_data(3, response)

# ─── Stage 4: Teenager — Self-Correction ─────────────────────────────────────

def generate_stage_4_teenager(teacher_provider: str, teacher_model: str, count: int = 60):
    """
    🧑 The teenager learns from mistakes.
    Teacher generates (broken_code, error_traceback, corrected_code) triplets.
    """
    print(f"🧑 Stage 4: Generating {count} self-correction examples...")
    
    prompt_template = """Generate {n} examples of broken Python code with its error and the fix.

Format each as JSON on one line:
{{"instruction": "Fix this code that crashes with a TypeError", "input": "def greet(name):\\n    return 'Hello ' + 42\\n\\nTraceback: TypeError: can only concatenate str to str", "thinking": "<reason>The traceback says TypeError when concatenating str and int.</reason>\\n<reason>The literal 42 is an integer. We need str(42) or use an f-string.</reason>\\n<reason>The fix is to convert 42 to a string or use f'Hello {{42}}'.</reason>", "output": "def greet(name):\\n    return f'Hello {{name}}'"}}

Include diverse error types:
- TypeError, NameError, IndexError, KeyError, AttributeError
- Import errors, indentation errors, logic bugs
- Race conditions, off-by-one errors, null reference patterns

Output ONLY the JSON lines, one per line. No markdown."""

    response = ask_teacher(prompt_template.format(n=count), teacher_provider, teacher_model)
    if not response:
        return
    
    _save_training_data(4, response)

# ─── Stage 5: Adult — Autonomous Mastery ─────────────────────────────────────

def generate_stage_5_adult(teacher_provider: str, teacher_model: str, count: int = 40):
    """
    🧠 The adult operates autonomously across multi-file, multi-tool workflows.
    Teacher generates full end-to-end task trajectories.
    """
    print(f"🧠 Stage 5: Generating {count} autonomous mastery examples...")
    
    prompt_template = """Generate {n} full end-to-end coding task trajectories.
Each trajectory should show an AI agent completing a real-world task using multiple steps and tools.

Format each as JSON on one line:
{{"instruction": "Add input validation to the user registration endpoint", "input": "The POST /api/users endpoint currently accepts any input without validation", "thinking": "<reason>Step 1: First I need to read the current endpoint code with get_file.</reason>\\n<reason>Step 2: I see the handler directly passes request.body to the DB. No validation.</reason>\\n<reason>Step 3: I need to add a validator that checks email format, password strength, and required fields.</reason>\\n<reason>Step 4: I should also add proper error responses for each validation failure.</reason>\\n<reason>Step 5: After implementing, I run the tests to verify nothing broke.</reason>\\n<reason>Step 6: Tests pass. I also add a new test specifically for the validation edge cases.</reason>", "output": "Added InputValidator class with email regex, password strength check, and required field validation. All 12 tests pass including 4 new validation tests."}}

Each trajectory must include:
- File reading steps
- Analysis/reasoning steps  
- Code modification steps
- Test execution and verification steps
- Error handling if tests fail

Output ONLY the JSON lines, one per line. No markdown."""

    response = ask_teacher(prompt_template.format(n=count), teacher_provider, teacher_model)
    if not response:
        return
    
    _save_training_data(5, response)

# ─── Utilities ───────────────────────────────────────────────────────────────

def _save_training_data(stage: int, raw_response: str):
    """Parses Teacher output, filters valid JSON lines, and appends to the stage dataset."""
    config = STAGES[stage]
    output_path = Path(config["dataset"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    valid_count = 0
    with open(output_path, "a", encoding="utf-8") as f:
        for line in raw_response.strip().split("\n"):
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
                # Quality gate: must have all required keys
                if all(k in data for k in ("instruction", "input", "thinking", "output")):
                    f.write(json.dumps(data) + "\n")
                    valid_count += 1
            except json.JSONDecodeError:
                continue  # Skip malformed lines from the Teacher
    
    print(f"✅ Stage {stage} ({config['name']}): Saved {valid_count} valid training examples to {output_path}")

def get_current_stage() -> int:
    """Determines which stage the model has completed based on existing datasets."""
    for stage_num in range(15, 0, -1):
        path = Path(STAGES[stage_num]["dataset"])
        if path.exists() and path.stat().st_size > 0:
            return stage_num
    return 0

# ─── Main Runner ─────────────────────────────────────────────────────────────

STAGE_GENERATORS = {
    1: generate_stage_1_infant,
    2: generate_stage_2_toddler,
    3: generate_stage_3_child,
    4: generate_stage_4_teenager,
    5: generate_stage_5_adult,
}

def run_distillation(
    stage: int = 1,
    teacher_provider: str = "ollama",
    teacher_model: str = "qwen3-coder:30b",
    count: int = 50
):
    """
    Run the Cognitive Curriculum Distillation for a specific stage.
    
    Usage:
        # Using your local Ollama model as a basic teacher:
        python -m packages.dataset_builder.distillation_pipeline --stage 1
        
        # Using GLM 5.2 as a powerful teacher (set env vars first):
        # SET TEACHER_API_KEY=your_key_here
        # SET TEACHER_BASE_URL=https://open.bigmodel.cn/api/paas/v4
        python -m packages.dataset_builder.distillation_pipeline --stage 3 --provider openai_compatible --model glm-4-plus
    """
    if stage not in STAGES and stage not in STAGE_GENERATORS:
        print(f"❌ Invalid stage {stage}. Must be 1-15.")
        return
    
    current = get_current_stage()
    if stage > current + 1:
        print(f"⚠️ You're at Stage {current}. Complete Stage {current + 1} first! (Baby steps!)")
        return
    
    print(f"\n{'='*60}")
    print(f"🧒 COGNITIVE CURRICULUM DISTILLATION — Stage {stage}: {STAGES[stage]['name'].upper()}")
    print(f"    Teacher: {teacher_provider}/{teacher_model}")
    print(f"{'='*60}\n")
    
    generator = STAGE_GENERATORS[stage]
    generator(teacher_provider, teacher_model, count)
    
    print(f"\n🎓 Stage {stage} dataset ready! Run trainer.py with --stage {stage} to begin learning.")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Cognitive Curriculum Distillation Pipeline")
    parser.add_argument("--stage", type=int, default=1, help="Developmental stage (1-15)")
    parser.add_argument("--provider", type=str, default="ollama", help="Teacher provider (ollama, openai_compatible)")
    parser.add_argument("--model", type=str, default="qwen3-coder:30b", help="Teacher model name")
    parser.add_argument("--count", type=int, default=50, help="Number of examples to generate")
    args = parser.parse_args()
    
    run_distillation(args.stage, args.provider, args.model, args.count)
