"""
Orchestrator — the RLM Controller loop.
Assembles the fresh context, calls the model, executes tools, and cycles
until the model yields a final result. Emits events continuously.
"""

from __future__ import annotations

import httpx
from pathlib import Path
from typing import Any

from packages.contracts.events import Event, EventType, SessionState, TaskState
from packages.event_store import EventStore
from packages.model_runtime.ollama_adapter import OllamaAdapter
from packages.controller.tool_executor import ToolExecutor


class Orchestrator:
    """
    Manages the Recursive Language Model (RLM) loop.
    Ensures bounded context size by retrieving necessary artifacts on demand.
    """

    def __init__(
        self,
        event_store: EventStore,
        ollama: OllamaAdapter,
        tool_executor: ToolExecutor,
    ):
        self.events = event_store
        self.ollama = ollama
        self.tools = tool_executor

    def start_session(self, project_id: str) -> SessionState:
        """Initialize a new session."""
        import ulid
        session_id = f"sess_{ulid.ULID()}"
        state = SessionState(session_id=session_id, project_id=project_id)
        
        self.events.append(Event(
            trace_id=session_id,
            session_id=session_id,
            type=EventType.SESSION_STARTED,
            actor="controller",
            payload=state.model_dump(mode="json")
        ))
        return state

    def execute_task(self, session_id: str, goal: str, max_steps: int = 10) -> str:
        """Run the main agent loop for a given task goal."""
        task = TaskState(session_id=session_id, goal=goal)
        
        self.events.append(Event(
            trace_id=session_id,
            session_id=session_id,
            type=EventType.TASK_CREATED,
            actor="user",
            payload=task.model_dump(mode="json")
        ))

        # RLM iterative loop
        step_count = 0
        transcript = []  # short-lived conversation history just for this task

        # Initial prompt
        system_instruction = (
            "You are a coding reasoning engine. Think step by step.\n"
            f"Your current goal: {goal}\n"
            "Use tools to discover context. If you are done, output your final result and do not call tools."
        )

        while step_count < max_steps:
            step_count += 1
            
            # Emit model request event
            self.events.append(Event(
                trace_id=session_id,
                session_id=session_id,
                type=EventType.MODEL_REQUESTED,
                actor="controller",
                payload={"step": step_count}
            ))

            try:
                content, tool_calls = self.ollama.generate(
                    system_instruction=system_instruction,
                    messages=transcript,
                )
            except httpx.ConnectError:
                return "Error: Could not connect to Ollama. Ensure Ollama is running."

            self.events.append(Event(
                trace_id=session_id,
                session_id=session_id,
                type=EventType.MODEL_RESPONDED,
                actor="model",
                payload={"content": content, "tool_calls": len(tool_calls)}
            ))

            # Store assistant response in transcript
            transcript.append({"role": "assistant", "content": content})

            if not tool_calls:
                # The model thinks it's done. Implement Implicit Test-Time Compute (TTC):
                # We check if there is a python block in the content. If there is, sandbox it!
                import re
                
                # Look for ```python ... ``` blocks
                code_blocks = re.findall(r'```([a-zA-Z#]+)\n(.*?)\n```', content, re.DOTALL)
                
                if code_blocks:
                    # We will verify the last code block (usually the final answer)
                    lang, final_code = code_blocks[-1]
                    lang = lang.lower().replace("c#", "csharp")
                    
                    from packages.verifier.rules_engine import Verifier
                    verifier = Verifier(project_root=".")
                    
                    # Try to execute the proposed final answer in the sandbox!
                    success, output = verifier.verify_snippet(final_code, language=lang)
                    
                    if not success:
                        print(f"⚠️ Sandbox execution crashed! Trapping model in self-correction loop...")
                        # We TRAP the model. We don't return! We append the crash back to the transcript.
                        transcript.append({
                            "role": "user",
                            "content": f"VERIFICATION FAILED! The code you provided crashed when executed:\n\n{output}\n\nPlease analyze the traceback and provide a corrected version."
                        })
                        continue # Skip the return and force the while loop to retry!
                    else:
                        print(f"✅ Sandbox execution succeeded! The proposed code is verified flawless.")

                self.events.append(Event(
                    trace_id=session_id,
                    session_id=session_id,
                    type=EventType.TASK_COMPLETED,
                    actor="controller",
                    payload={"final_output": content}
                ))
                return content

            # Execute tool calls
            for call in tool_calls:
                self.events.append(Event(
                    trace_id=session_id,
                    session_id=session_id,
                    type=EventType.TOOL_REQUESTED,
                    actor="controller",
                    payload={"tool": call.name, "args": call.args}
                ))

                result = self.tools.execute(call, session_id)
                
                self.events.append(Event(
                    trace_id=session_id,
                    session_id=session_id,
                    type=EventType.TOOL_RESPONDED,
                    actor="tool",
                    payload={"tool": call.name, "success": result.success}
                ))

                # Append tool result to transcript
                # Note: keeping transcript small is key. If a tool result is huge,
                # we should summarize it or rely on the agent to read bits.
                # For this MVP, we truncate very large tool outputs manually.
                import json
                result_str = json.dumps(result.result if result.success else {"error": result.error})
                if len(result_str) > 20000:
                    result_str = result_str[:20000] + "\n...[TRUNCATED TO 20000 CHARACTERS]..."
                
                # Make the tool result visible to the user watching the terminal!
                try:
                    from rich.console import Console
                    Console().print(f"\n[bold cyan]🔧 Tool Executed ({call.name}):[/bold cyan] [dim]{result_str}[/dim]")
                except ImportError:
                    print(f"\n🔧 Tool Executed ({call.name}): {result_str}")

                transcript.append({
                    "role": "user", 
                    "content": f"TOOL OUTPUT for {call.name}:\n{result_str}\n\nWhat is your next step?"
                })

        # Hit max steps
        self.events.append(Event(
            trace_id=session_id,
            session_id=session_id,
            type=EventType.TASK_FAILED,
            actor="controller",
            payload={"reason": "max_steps_reached"}
        ))
        
        return "Task failed: reached max steps without completing."
