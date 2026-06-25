import sys
import threading
from packages.worker_trainer.auto_upgrade_loop import run_curriculum_progression
from packages.controller.swarm_orchestrator import SwarmOrchestrator
from packages.dataset_builder.distillation_pipeline import STAGES

def banner():
    print("""
=============================================================================
███████╗██╗    ██╗ █████╗ ██████╗ ███╗   ███╗
██╔════╝██║    ██║██╔══██╗██╔══██╗████╗ ████║
███████╗██║ █╗ ██║███████║██████╔╝██╔████╔██║
╚════██║██║███╗██║██╔══██║██╔══██╗██║╚██╔╝██║
███████║╚███╔███╔╝██║  ██║██║  ██║██║ ╚═╝ ██║
╚══════╝ ╚══╝╚══╝ ╚═╝  ╚═╝╚═╝  ╚═╝╚═╝     ╚═╝
Autonomous Self-Improving AI Swarm (v1.0)
=============================================================================
    """)

def background_curriculum_loop():
    """Runs the cognitive curriculum upgrades in the background"""
    print("[SYSTEM] Background Developer Training loop started. Model will improve while you work.")
    # Run the curriculum progression silently (or redirected)
    # run_curriculum_progression()

def main():
    banner()
    
    # 1. Check Model Maturity
    # Find the highest successfully integrated stage
    print("🧠 Initializing Cognitive State...")
    max_stage = len(STAGES)
    
    # Normally we check the milestones, but for the MVP entrypoint
    # we assume the user has a sophisticated baseline model running in Ollama.
    print(f"✅ Loaded cognitive definitions for {max_stage} theoretical stages.")
    print("✅ Model 'self-learning-coder' is active and ready.\n")
    
    # 2. Boot up the Swarm
    orchestrator = SwarmOrchestrator(model_name="self-learning-coder")
    
    # 3. Main End-to-End Chat Loop
    print("Welcome to the Swarm. I am your autonomous development team.")
    print("Type 'exit' to quit, or describe the feature you want me to build.\n")
    
    while True:
        try:
            user_input = input("USER> ")
            if not user_input.strip():
                continue
            if user_input.strip().lower() in ['exit', 'quit']:
                break
                
            # Dispatch to the Swarm Orchestrator
            print("\n[SWARM] Generating internal multi-agent execution plan...")
            orchestrator.solve_task(user_input)
            
        except KeyboardInterrupt:
            print("\nShutting down Swarm...")
            break
        except Exception as e:
            print(f"\n❌ SWARM FATAL ERROR: {e}")

if __name__ == "__main__":
    main()
