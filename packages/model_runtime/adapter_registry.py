"""
Adapter Registry — tracks versions of LoRA adapters in the graph and disk.
Supports hot-swapping specific reasoning/domain capabilities without freezing
the base model.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field
import uuid


class AdapterVersion(BaseModel):
    """Metadata for a fine-tuned LoRA adapter."""
    adapter_id: str = Field(default_factory=lambda: f"lora_{uuid.uuid4().hex}")
    name: str  # reasoning_v1, tool_use_expert, csharp_domain
    base_model: str
    path: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    status: str = "evaluating"  # evaluating, promoted, archived
    metrics: dict[str, float] = Field(default_factory=dict)


class AdapterRegistry:
    """
    Manages loading, saving, and promoting LoRA adapters.
    (MVP dummy implementation representing Unsloth PEFT adapter pointers)
    """

    def __init__(self, checkpoints_dir: str | Path = "data/checkpoints/adapters"):
        self.checkpoints_dir = Path(checkpoints_dir)
        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)
        self.registry_file = self.checkpoints_dir / "registry.json"
        
        self.adapters: dict[str, AdapterVersion] = self._load_registry()

    def _load_registry(self) -> dict[str, AdapterVersion]:
        if not self.registry_file.exists():
            return {}
        with open(self.registry_file, "r") as f:
            data = json.load(f)
            return {k: AdapterVersion(**v) for k, v in data.items()}

    def _save_registry(self) -> None:
        data = {k: v.model_dump(mode="json") for k, v in self.adapters.items()}
        with open(self.registry_file, "w") as f:
            json.dump(data, f, indent=2)

    def register_adapter(self, name: str, base_model: str, path: str) -> AdapterVersion:
        """Register a newly trained adapter."""
        adapter = AdapterVersion(name=name, base_model=base_model, path=path)
        self.adapters[adapter.adapter_id] = adapter
        self._save_registry()
        return adapter

    def update_metrics(self, adapter_id: str, metrics: dict[str, float]) -> None:
        """Update evaluation metrics."""
        if adapter_id in self.adapters:
            self.adapters[adapter_id].metrics = metrics
            self._save_registry()

    def promote_adapter(self, adapter_id: str) -> None:
        """Promote an adapter to active production status."""
        if adapter_id in self.adapters:
            self.adapters[adapter_id].status = "promoted"
            self._save_registry()
            # Here: You'd also push an event to the EventStore so the Controller knows to hot-swap
            
    def get_active_adapter(self, category_prefix: str) -> AdapterVersion | None:
        """Get the current promoted adapter for a category (e.g. 'reasoning')."""
        candidates = [
            a for a in self.adapters.values() 
            if a.status == "promoted" and a.name.startswith(category_prefix)
        ]
        if candidates:
            # Sort by highest score or newest
            return sorted(candidates, key=lambda a: a.created_at)[-1]
        return None
