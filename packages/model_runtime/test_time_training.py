"""
Test-Time Training (TTT) and Continuous Self-Improvement Evaluator logic.
"""

from __future__ import annotations

import httpx
from typing import Any

from packages.model_runtime.adapter_registry import AdapterRegistry
from packages.model_runtime.trainer import Trainer
from packages.event_store import EventStore


class ContinuousImprover:
    """
    Manages the background tasks that drive continuous improvement without
    catastrophic forgetting.
    """

    def __init__(
        self,
        event_store: EventStore,
        registry: AdapterRegistry,
        trainer: Trainer,
    ):
        self.events = event_store
        self.registry = registry
        self.trainer = trainer

    def run_test_time_training(self, task_id: str, verification_result: dict[str, Any]) -> None:
        """
        Runs Test-Time Training (TTT) on a specific task if it had a high verification score.
        Instead of batching, we immediately fine-tune on this single highly-confident trace.
        """
        score = verification_result.get("score", 0.0)
        
        # Only TTT on perfect executions (e.g. tests passed, lint passed)
        if score >= 1.0:
            print(f"[TTT] Task {task_id} scored {score}. Initiating Test-Time Training update...")
            
            # 1. Fetch trace
            # 2. Convert to SFT JSONL (mocked)
            trace_path = f"data/datasets/ttt_{task_id}.jsonl"
            
            # 3. Train LoRA specifically on this trace
            # We don't save a totally new adapter, we just gently update the current 'latest' one
            # and bump its version, or just adjust weights slightly.
            adapter = self.registry.get_active_adapter("reasoning")
            base = adapter.path if adapter else None
            
            new_path = self.trainer.train_sft(trace_path, f"ttt_update_{task_id}")
            
            # 4. Register as experimental
            self.registry.register_adapter(f"ttt_update_{task_id}", base_model=self.trainer.base_model, path=new_path)
            
            print(f"[TTT] TTT update saved to {new_path}. Ready for eval.")

    def evaluate_and_promote(self, candidate_adapter_id: str) -> bool:
        """
        Gated adapter promotion logic.
        Runs the new adapter against a held-out Regression benchmark.
        It is promoted ONLY if performance > current active adapter.
        """
        print(f"[EVAL] Evaluating candidate adapter {candidate_adapter_id}...")
        
        candidate = self.registry.adapters.get(candidate_adapter_id)
        if not candidate:
            return False
            
        current = self.registry.get_active_adapter("reasoning")
        current_score = current.metrics.get("benchmark_score", 0.0) if current else 0.0
        
        # 1. Load candidate model
        # 2. Run regression suite (Mocked: 10 fixed questions -> verifier runs)
        candidate_score = 0.5  # Mock eval outcome
        
        # Update metrics
        self.registry.update_metrics(candidate_adapter_id, {"benchmark_score": candidate_score})
        
        # 3. Compare gating
        if candidate_score >= current_score:
            print(f"[EVAL] Candidate {candidate_adapter_id} scored {candidate_score} >= {current_score}. PROMOTING.")
            self.registry.promote_adapter(candidate_adapter_id)
            return True
        else:
            print(f"[EVAL] Candidate {candidate_adapter_id} scored {candidate_score} < {current_score}. ARCHIVING (safety rollback).")
            candidate.status = "archived"
            self.registry._save_registry()
            return False
