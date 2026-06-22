"""
Curriculum generator — implements a Challenger -> Solver self-play mechanism.
"""

from __future__ import annotations

import httpx
from typing import Any

from packages.model_runtime.ollama_adapter import OllamaAdapter


class CurriculumGenerator:
    """
    Given raw knowledge markdown, generates synthetic training tasks.
    A 'Challenger' model generates a hard task based on the docs.
    A 'Solver' agent attempts the task, creating a trace.
    """

    def __init__(self, ollama: OllamaAdapter):
        self.ollama = ollama

    def synthesize_task(self, context_markdown: str) -> str:
        """Use the model to generate a coding challenge based on raw docs."""
        system_instruction = (
            "You are a Senior Staff Engineer. Given the following documentation, "
            "generate a complex, multi-step coding task that tests these concepts. "
            "Output ONLY the task description."
        )
        messages = [{"role": "user", "content": f"Documentation:\n{context_markdown}"}]
        
        try:
            content, _ = self.ollama.generate(system_instruction, messages, temperature=0.7)
            return content.strip()
        except httpx.ConnectError:
            return "Failed to connect to model."
            
    def run_self_play(self, context_markdown: str, orchestrator: Any) -> dict[str, Any]:
        """
        End-to-End synthetic training pipeline:
        1. Generate task
        2. Give to orchestrator
        3. Trace is saved naturally via event store!
        """
        task_goal = self.synthesize_task(context_markdown)
        if "Failed" in task_goal:
            return {"success": False, "error": "Synthesis failed"}
            
        session = orchestrator.start_session("synthetic_training")
        orchestrator.execute_task(session.session_id, task_goal, max_steps=15)
        
        return {"success": True, "session_id": session.session_id, "task": task_goal}
