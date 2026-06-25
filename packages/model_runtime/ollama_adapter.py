"""
Model Adapter — connects to Ollama, formats system prompts with tool definitions,
and parses simple TOOL::{...} outputs from the model.
"""

from __future__ import annotations

import json
from typing import Any

from ollama import Client

from packages.contracts.tools import TOOL_REGISTRY, ToolCall


class OllamaAdapter:
    """
    Connects to Ollama specifically for the Qwen2.5-Coder model series.
    Injects RLM-style tool definitions and parses explicit tool-call syntax.
    """

    def __init__(self, host: str = "http://localhost:11434", default_model: str = "qwen2.5-coder:1.5b"):
        self.client = Client(host=host)
        self.model = default_model

    def _build_system_prompt(self, system_instruction: str) -> str:
        """Build the system prompt strictly matching the architecture's requirements."""
        prompt = system_instruction + "\n\nYou have the following tools available:\n"
        for t in TOOL_REGISTRY:
            prompt += f"- {t.name}: {t.description}\n"
            prompt += f"  Parameters: {json.dumps(t.parameters)}\n"

        prompt += "\nTo call a tool, you MUST output a line exactly starting with TOOL:: and followed by JSON. For example:\n"
        prompt += 'TOOL::{"name": "get_file", "args": {"path": "src/main.py"}}\n'
        prompt += "\nOnly call one tool at a time. Wait for the tool result before continuing."
        return prompt

    def generate(self, system_instruction: str, messages: list[dict[str, str]], temperature: float = 0.2, inject_tools: bool = True) -> tuple[str, list[ToolCall]]:
        """
        Generate a response and parse out any tool calls.
        Returns (full_response_text, list_of_tool_calls).
        """
        sys_prompt = self._build_system_prompt(system_instruction) if inject_tools else system_instruction
        
        formatted_messages = [
            {"role": "system", "content": sys_prompt},
            *messages,
        ]

        try:
            response = self.client.chat(
                model=self.model,
                messages=formatted_messages,
                options={"temperature": temperature},
                stream=True,
            )
            print("\n[model] ", end="", flush=True)
            content = ""
            for chunk in response:
                txt = chunk["message"].get("content", "")
                if txt:
                    print(txt, end="", flush=True)
                    content += txt
                    
                    # Live check if we finished a TOOL call
                    idx = content.find("TOOL::")
                    if idx != -1:
                        start_brace = content.find("{", idx)
                        if start_brace != -1:
                            ob = 0
                            found_close = False
                            for c in content[start_brace:]:
                                if c == '{': ob += 1
                                elif c == '}': ob -= 1
                                if c == '}' and ob == 0:
                                    found_close = True
                                    break
                            if found_close:
                                # We have a complete JSON object! Break the stream early!
                                break
            print() # newline after generation
            
            # If the model hallucinates past the tool call (fake outputs), truncate to save context limit
            first_tool_idx = content.find("TOOL::")
            if first_tool_idx != -1:
                end_of_line = content.find("\n", first_tool_idx)

        except Exception as e:
            if "connect" in str(e).lower() or "ConnectionError" in str(type(e)):
                raise ConnectionError("OLLAMA OFFLINE: Could not connect to local Ollama runtime. Please start Ollama and run `ollama pull qwen2.5-coder:1.5b`")
            else:
                raise e
        
        tool_calls = []
        search_idx = 0
        while True:
            idx = content.find("TOOL::", search_idx)
            if idx == -1:
                break
                
            start_brace = content.find("{", idx)
            if start_brace == -1:
                search_idx = idx + 6
                continue
                
            open_braces = 0
            end_brace = -1
            for i in range(start_brace, len(content)):
                if content[i] == '{':
                    open_braces += 1
                elif content[i] == '}':
                    open_braces -= 1
                    if open_braces == 0:
                        end_brace = i
                        break
                        
            if end_brace != -1:
                json_str = content[start_brace:end_brace + 1]
                try:
                    payload = json.loads(json_str)
                    tool_calls.append(ToolCall(name=payload["name"], args=payload.get("args", {})))
                except json.JSONDecodeError as e:
                    print(f"\n[model_runtime] Failed to parse TOOL JSON: {e} -> `{json_str}`")
                    # Inject an error tool call so the agent sees its mistake and fixes it!
                    tool_calls.append(ToolCall(
                        name="system_syntax_error", 
                        args={"error": f"JSONDecodeError: {e}. Remember to use strict JSON with double quotes!"}
                    ))
                
                # Truncate content to exactly AFTER the first tool call to drop hallucinations
                content = content[:end_brace + 1]
                break
            else:
                search_idx = idx + 6

        return content, tool_calls

    def embed(self, text: str, model: str = "nomic-embed-text") -> list[float]:
        """Generate embedding for semantic memory integration."""
        response = self.client.embeddings(model=model, prompt=text)
        return response["embedding"]

    def ping(self) -> bool:
        """Check connection."""
        try:
            self.client.list()
            return True
        except Exception:
            return False
