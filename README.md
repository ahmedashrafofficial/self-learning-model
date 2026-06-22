# Self-Learning AI Coding Model

A self-learning AI coding agent that separates **reasoning** (model weights) from **knowledge** (external memory), using:

- 🧠 **Qwen2.5-Coder-1.5B** — small, reasoning-only model with LoRA adapters
- 🔴 **Redis** — hot session state, sub-ms access
- 🔵 **Qdrant** — semantic memory, vector search
- 🟢 **Neo4j** — code graph + session provenance
- 📁 **Artifact Store** — exact files, source of truth
- 📜 **Event Log** — append-only, replayable history

## Quick Start

```bash
# Start infrastructure
docker compose -f infra/docker/docker-compose.yml up -d

# Install Python dependencies
pip install -e ".[dev]"

# Run the CLI
python -m apps.cli
```

## Architecture

```
User → Controller → [Redis | Qdrant | Neo4j | Artifacts]
                         ↓
              Fresh Bounded Context (~500-1000 tokens)
                         ↓
              Qwen2.5-Coder-1.5B + LoRA
                         ↓
              Output → Write-back to all stores
```

See `how to train ai model on coding.md` for the full research behind this architecture.
