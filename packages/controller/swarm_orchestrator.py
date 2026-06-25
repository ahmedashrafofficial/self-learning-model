import json
import logging
import traceback
from typing import List, Dict, Any, Optional

from packages.verifier.rules_engine import Verifier
from packages.controller.tool_executor import ToolExecutor
from packages.model_runtime.ollama_adapter import OllamaAdapter
from packages.retrieval.artifact_store import ArtifactStore
from packages.retrieval.qdrant_client import QdrantClient
from packages.graph.neo4j_client import Neo4jClient
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger("SwarmOrchestrator")

class SwarmOrchestrator:
    """
    A multi-agent swarm architecture using a SINGLE 1.5B model in VRAM.
    It simulates a team (Planner, Coder, Reviewer) by rotating System Prompts
    and running them sequentially on the exact same model instance.
    """
    
    def __init__(self, model_name: str = "self-learning-coder", host: str = "http://localhost:11434"):
        self.model = OllamaAdapter(default_model=model_name, host=host)
        self.verifier = Verifier(project_root=".")
        self.tool_executor = ToolExecutor(
            artifact_store=ArtifactStore(),
            qdrant_client=None, # Mock for stand-alone
            neo4j_client=None,  # Mock for stand-alone
            verifier=self.verifier,
            workspace_root=Path(".")
        )

    def generate_with_role(self, role_system_prompt: str, user_prompt: str, temperature: float = 0.2) -> str:
        """Helper to invoke the model, allowing TOOL loops until completion."""
        user_msg = {"role": "user", "content": user_prompt}
        messages = [user_msg]
        
        logger.info(f"🧠 Prompting model with role: {role_system_prompt[:50]}...")
        
        # Tool execution loop
        executed_signatures = set()
        
        for _ in range(15): # Limit to 15 tool calls per turn to prevent infinite loops, but permit complex multi-step tests.
            result, tool_calls = self.model.generate(
                system_instruction=role_system_prompt, 
                messages=messages, 
                temperature=temperature
            )
            messages.append({"role": "assistant", "content": result})
            
            if not tool_calls:
                return result
                
            for call in tool_calls:
                sig = f"{call.name}:{str(call.args)}"
                if sig in executed_signatures:
                    logger.warning(f"⚠️ Caught cyclical hallucination loop on tool '{call.name}'. Injecting termination warning.")
                    messages.append({
                        "role": "user",
                        "content": f"CRITICAL SYSTEM WARNING: You have already executed the exactly identical tool `{call.name}` with these exact arguments previously in this thought process. You are stuck in a repeating loop. STOP executing tools and give your final output immediately."
                    })
                    continue
                    
                executed_signatures.add(sig)
                
                logger.info(f"   🔧 Agent using tool: {call.name}({call.args})")
                tool_res = self.tool_executor.execute(call, session_id="swarm_test")
                messages.append({
                    "role": "user", 
                    "content": f"TOOL OUTPUT for {call.name}:\nSuccess: {tool_res.success}\nData: {tool_res.result or tool_res.error}"
                })
        
        return result

    def solve_task(self, task_description: str, max_revision_loops: int = 5) -> Dict[str, Any]:
        """
        Orchestrates the Swarm:
        1. Planner decomposes the task.
        2. Coder writes the code.
        3. Reviewer strictly critiques it.
        4. Loop back to Coder if Reviewer finds flaws.
        """
        logger.info(f"🚀 SWARM ACTIVATED for task: {task_description[:50]}...")
        
        # ─── AGENT 1: THE PLANNER ───
        planner_prompt = (
            "You are an elite Software Architect. Break down the user's task into clear, numbered logical steps. "
            "Do not write the final code. Just provide the technical architecture and step-by-step plan."
        )
        plan = self.generate_with_role(planner_prompt, f"Task: {task_description}", temperature=0.3)
        logger.info(f"📋 PLANNER OUTPUT:\n{plan}\n" + "-"*50)
        
        # ─── INITIAL CODER ───
        coder_prompt = (
            "You are an Expert Programmer. Follow the provided Architectural Plan to write the complete implementation code. "
            "Only output the code, enclosed in markdown blocks. Do not add conversational filler."
        )
        coder_input = f"Task: {task_description}\n\nArchitectural Plan:\n{plan}"
        current_code = self.generate_with_role(coder_prompt, coder_input, temperature=0.1)
        logger.info(f"💻 CODER INITIAL OUTPUT:\n{current_code[:200]}...\n" + "-"*50)
        
        review_history = []
        
        # ─── THE CRITIQUE & REVISION LOOP (CODER vs REVIEWER) ───
        for loop_idx in range(1, max_revision_loops + 1):
            logger.info(f"🔍 SWARM LOOP {loop_idx}/{max_revision_loops}: Reviewer phase...")
            
            reviewer_prompt = (
                "You are an adversarial Security/Code Reviewer. Read the actual code implementation. "
                "Look for edge cases, missing error handling, race conditions, optimization flaws, or logic bugs. "
                "CRITICAL INSTRUCTION: If you run a verification tool (like run_lint or run_tests) and the output contains 'passed: True', you MUST accept it as true. Do not invent or hallucinate issues if the tools report success. "
                "If the code is PERFECT or the tools have verified it, output exactly and only: PASSED. "
                "If there are issues, list them clearly and explain how to fix them."
            )
            reviewer_input = f"Original Task: {task_description}\n\nCurrent Implementation:\n{current_code}"
            
            review = self.generate_with_role(reviewer_prompt, reviewer_input, temperature=0.2)
            review_history.append(review)
            logger.info(f"🧐 REVIEWER VERDICT:\n{review}\n" + "-"*50)
            
            if "PASSED" in review.strip() and len(review.strip()) < 30:
                logger.info("✅ REVIEWER APPROVED THE CODE! Swarm execution finished.")
                
                # --- NEW: ORGANIC EXPERIENCE LOGGING ---
                organic_file = Path("data/datasets/organic_experience.jsonl")
                organic_file.parent.mkdir(parents=True, exist_ok=True)
                with open(organic_file, "a", encoding="utf-8") as f:
                    entry = {
                        "instruction": task_description,
                        "output": current_code
                    }
                    f.write(json.dumps(entry) + "\n")
                logger.info("💾 Saved successful organic experience to dataset for nightly training.")
                
                break
            
            if loop_idx == max_revision_loops:
                logger.warning("⚠️ Max swarm loops reached. Continuing with latest code.")
                break
                
            # If rejected, back to Coder
            logger.info(f"🛠️ SWARM LOOP {loop_idx}: Coder is fixing the issues...")
            revisor_prompt = (
                "You are an Expert Programmer. Your previous code was reviewed and issues were found. "
                "Read the reviewer's feedback and rewrite the complete code to fix ALL issues. "
                "Only output the fixed code in markdown blocks."
            )
            revisor_input = (
                f"Task: {task_description}\n"
                f"Previous Code:\n{current_code}\n\n"
                f"Reviewer Feedback:\n{review}"
            )
            current_code = self.generate_with_role(revisor_prompt, revisor_input, temperature=0.1)
        
        logger.info("🏁 SWARM EXECUTION COMPLETE.")
        return {
            "task": task_description,
            "plan": plan,
            "final_code": current_code,
            "review_cycles": len(review_history),
            "reviewer_logs": review_history
        }

if __name__ == "__main__":
    # Test the standalone swarm script
    orchestrator = SwarmOrchestrator()
    task = "Write a Python FastApi endpoint to process a payment, deduct inventory, and send a notification email. Ensure it's resilient to partial failures."
    
    result = orchestrator.solve_task(task, max_revision_loops=2)
    
    print("\n\n" + "="*80)
    print("🏆 FINAL SWARM RESULT")
    print("="*80)
    print(result['final_code'])
