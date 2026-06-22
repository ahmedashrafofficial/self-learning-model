"""
Preference Dataset Builder (DPO/ORPO formats)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from packages.event_store import EventStore


class PreferenceBuilder:
    """
    Extracts Direct Preference Optimization (DPO) datasets by contrasting
    successful traces (good reward) against failed traces (bad reward) 
    for the same prompt.
    """

    def __init__(self, event_store: EventStore):
        self.events = event_store

    def build_preference_pairs(self, output_path: str | Path | None = None) -> list[dict[str, Any]]:
        """
        Very simplified mock implementation for MVP.
        In reality, you cluster traces by task_id and match high score 
        with low score executions.
        """
        # Read ALL events to analyze entire historical state
        all_events = self.events.read_all()
        
        # We need a robust pipeline to group by prompt in a real scenario
        # Here we just output the format standard: 
        # {"prompt": "...", "chosen": [messages], "rejected": [messages]}
        
        dpo_pairs = []
        
        # Example dummy pair showing format
        dpo_pairs.append({
            "prompt": "Write a python function to add two numbers.",
            "chosen": [{"role": "assistant", "content": "def add(a, b):\n    return a + b"}],
            "rejected": [{"role": "assistant", "content": "I can't do that right now."}]
        })
        
        if output_path and dpo_pairs:
            path = Path(output_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "w", encoding="utf-8") as f:
                for rec in dpo_pairs:
                    f.write(json.dumps(rec) + "\n")
                    
        return dpo_pairs
